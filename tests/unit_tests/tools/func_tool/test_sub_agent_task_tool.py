# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""CI-level tests for SubAgentTaskTool (AgenticNode-based execution)."""

import asyncio
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from openai.types.responses import ResponseFunctionToolCall

from datus.configuration.agent_config import AgentConfig
from datus.configuration.node_type import NodeType
from datus.models.session_manager import SessionManager
from datus.schemas.action_history import (
    SUBAGENT_COMPLETE_ACTION_TYPE,
    ActionHistory,
    ActionHistoryManager,
    ActionRole,
    ActionStatus,
)
from datus.schemas.agent_models import ScopedContext
from datus.tools.func_tool.base import FuncToolResult
from datus.tools.func_tool.sub_agent_task_tool import (
    BUILTIN_SUBAGENT_DESCRIPTIONS,
    NODE_CLASS_MAP,
    SubAgentTaskTool,
)
from datus.utils.constants import HIDDEN_SYS_SUB_AGENTS, SYS_SUB_AGENTS
from tests.helpers.tool_definitions import registered_test_tool

# Built-ins offered only when their prerequisite exists (ontology_analyst needs an ontology).
CONDITIONAL_SYS_SUB_AGENTS = {"ontology_analyst"}


@pytest.fixture
def mock_agent_config():
    config = Mock(spec=AgentConfig)
    config.db_type = "sqlite"
    config.current_datasource = "test_db"
    config.agentic_nodes = {
        "chat": {"model": "default"},
        "gen_sql": {"model": "default", "system_prompt": "gen_sql", "node_class": "gen_sql"},
        "sales_analyst": {
            "model": "default",
            "node_class": "gen_sql",
            "agent_description": "Sales data specialist",
        },
    }
    config.sub_agent_config.side_effect = lambda name: config.agentic_nodes.get(name)
    return config


@pytest.fixture
def task_tool(mock_agent_config):
    return SubAgentTaskTool(agent_config=mock_agent_config)


# ── Initialization ─────────────────────────────────────────────────


@pytest.mark.ci
class TestInit:
    def test_init_only_requires_agent_config(self, mock_agent_config):
        tool = SubAgentTaskTool(agent_config=mock_agent_config)
        assert tool.agent_config is mock_agent_config
        assert tool._action_bus is None
        assert tool._interaction_broker is None


# ── available_tools ────────────────────────────────────────────────


@pytest.mark.ci
class TestAvailableTools:
    def test_returns_task_function_tool(self, task_tool):
        tools = task_tool.available_tools()
        assert len(tools) == 1
        assert tools[0].name == "task"

    def test_tool_has_correct_schema(self, task_tool):
        tools = task_tool.available_tools()
        schema = tools[0].params_json_schema
        assert "type" in schema["properties"]
        assert "prompt" in schema["properties"]
        assert set(schema["required"]) == {"type", "prompt", "description"}

    @pytest.mark.asyncio
    async def test_repairs_arguments_for_replay_without_executing(self, task_tool):
        tool = task_tool.available_tools()[0]
        task_tool.task = AsyncMock(return_value=FuncToolResult(result={"session_id": "child-1"}))
        raw_args = '{"type":"gen_sql","prompt":"show sales","description":"sales query",}'
        raw_tool_call = ResponseFunctionToolCall(
            arguments=raw_args,
            call_id="call_task",
            name="task",
            type="function_call",
        )
        tool_ctx = SimpleNamespace(
            tool_call_id="call_task",
            tool_arguments=raw_args,
            tool_call=raw_tool_call,
        )

        result = await tool.on_invoke_tool(tool_ctx, raw_args)

        assert result["success"] == 0
        assert "not executed" in result["error"]
        task_tool.task.assert_not_awaited()
        assert json.loads(tool_ctx.tool_arguments)["prompt"] == "show sales"
        assert json.loads(raw_tool_call.arguments)["description"] == "sales query"

        retry_args = json.dumps(
            {
                "type": "gen_sql",
                "prompt": "show sales",
                "description": "sales query",
            }
        )
        retry_tool_call = ResponseFunctionToolCall(
            arguments=retry_args,
            call_id="call_task_retry",
            name="task",
            type="function_call",
        )
        retry_ctx = SimpleNamespace(
            tool_call_id="call_task_retry",
            tool_arguments=retry_args,
            tool_call=retry_tool_call,
        )

        retry_result = await tool.on_invoke_tool(retry_ctx, retry_args)

        assert retry_result["success"] == 1
        task_tool.task.assert_awaited_once_with(
            call_id="call_task_retry",
            type="gen_sql",
            prompt="show sales",
            description="sales query",
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "extra",
        [
            {"laceholder": "x"},
            {"call_id": "model-supplied"},
            {"unknown_a": 1, "unknown_b": {"nested": True}},
        ],
        ids=["garbled-key", "wrapper-owned-key", "multiple-unknown-keys"],
    )
    async def test_unsupported_arguments_are_dropped_instead_of_raising(self, task_tool, extra):
        """Undeclared keys must never reach ``task()``.

        ``strict_json_schema=False`` lets a provider forward keys the schema
        never declared; splatting them raised TypeError out of ``on_invoke_tool``
        and killed the whole streaming run.
        """
        tool = task_tool.available_tools()[0]
        task_tool.task = AsyncMock(return_value=FuncToolResult(result={"session_id": "child-1"}))
        payload = {"type": "gen_sql", "prompt": "show sales", "description": "sales query", **extra}
        raw_args = json.dumps(payload)
        tool_ctx = SimpleNamespace(
            tool_call_id="call_task_extra",
            tool_arguments=raw_args,
            tool_call=ResponseFunctionToolCall(
                arguments=raw_args,
                call_id="call_task_extra",
                name="task",
                type="function_call",
            ),
        )

        result = await tool.on_invoke_tool(tool_ctx, raw_args)

        assert result["success"] == 1
        task_tool.task.assert_awaited_once_with(
            call_id="call_task_extra",
            type="gen_sql",
            prompt="show sales",
            description="sales query",
        )

    @pytest.mark.asyncio
    async def test_unsupported_arguments_still_surface_missing_required_ones(self, task_tool):
        """Dropping unknown keys must not mask a genuinely missing required argument."""
        tool = task_tool.available_tools()[0]
        raw_args = json.dumps({"laceholder": "x", "prompt": "show sales"})
        tool_ctx = SimpleNamespace(
            tool_call_id="call_task_missing",
            tool_arguments=raw_args,
            tool_call=ResponseFunctionToolCall(
                arguments=raw_args,
                call_id="call_task_missing",
                name="task",
                type="function_call",
            ),
        )

        result = await tool.on_invoke_tool(tool_ctx, raw_args)

        assert result["success"] == 0
        assert "Missing required parameter: type" in result["error"]


# ── _get_available_types ───────────────────────────────────────────


@pytest.mark.ci
class TestGetAvailableTypes:
    def test_includes_gen_sql(self, task_tool):
        types = task_tool._get_available_types()
        assert "gen_sql" in types

    def test_semantic_modeling_is_available(self, task_tool):
        assert "semantic_modeling" in task_tool._get_available_types()

    def test_includes_custom_subagent(self, task_tool):
        types = task_tool._get_available_types()
        assert "sales_analyst" in types

    def test_excludes_chat(self, task_tool):
        types = task_tool._get_available_types()
        assert "chat" not in types

    def test_includes_agent_without_node_class(self):
        """Subagent without node_class should still be discovered (defaults to gen_sql)."""
        config = Mock(spec=AgentConfig)
        config.current_datasource = "default"
        config.agentic_nodes = {
            "chat": {"model": "default"},
            "custom": {"model": "default"},  # no node_class
        }
        tool = SubAgentTaskTool(agent_config=config)
        types = tool._get_available_types()
        assert "gen_sql" in types
        assert "custom" in types

    def test_excludes_scoped_agent_wrong_datasource(self):
        """Subagent with scoped_context bound to a different datasource should be excluded."""
        config = Mock(spec=AgentConfig)
        config.current_datasource = "default"
        config.agentic_nodes = {
            "chat": {"model": "default"},
            "scoped_agent": {
                "model": "default",
                "node_class": "gen_sql",
                "scoped_context": {"datasource": "other_ds", "tables": "t1"},
            },
        }
        tool = SubAgentTaskTool(agent_config=config)
        types = tool._get_available_types()
        assert "scoped_agent" not in types

    def test_includes_scoped_agent_matching_datasource(self):
        """Subagent with scoped_context matching current datasource should be included."""
        config = Mock(spec=AgentConfig)
        config.current_datasource = "sales"
        config.agentic_nodes = {
            "chat": {"model": "default"},
            "scoped_agent": {
                "model": "default",
                "node_class": "gen_sql",
                "scoped_context": {"datasource": "sales", "tables": "orders"},
            },
        }
        tool = SubAgentTaskTool(agent_config=config)
        types = tool._get_available_types()
        assert "scoped_agent" in types

    def test_includes_agent_without_scoped_context(self):
        """Subagent without scoped_context should not be filtered by datasource."""
        config = Mock(spec=AgentConfig)
        config.current_datasource = "default"
        config.agentic_nodes = {
            "chat": {"model": "default"},
            "global_agent": {
                "model": "default",
                "node_class": "gen_sql",
                "agent_description": "A global agent",
            },
        }
        tool = SubAgentTaskTool(agent_config=config)
        types = tool._get_available_types()
        assert "global_agent" in types

    def test_explicit_list_filters_out_unknown_types(self, caplog):
        """Unknown types in explicit allowed_subagents are skipped with a warning."""
        config = Mock(spec=AgentConfig)
        config.current_datasource = "default"
        config.agentic_nodes = {"chat": {"model": "default"}}
        tool = SubAgentTaskTool(
            agent_config=config,
            allowed_subagents=["gen_sql", "nonexistent_foo", "explore"],
            parent_node_name="chat",
        )

        import logging

        with caplog.at_level(logging.WARNING, logger="datus.tools.func_tool.sub_agent_task_tool"):
            types = tool._get_available_types()

        assert "gen_sql" in types
        assert "explore" in types
        assert "nonexistent_foo" not in types
        assert any("nonexistent_foo" in rec.message for rec in caplog.records)

    def test_explicit_list_excludes_self(self):
        """The parent node name is excluded even if listed in allowed_subagents."""
        config = Mock(spec=AgentConfig)
        config.current_datasource = "default"
        config.agentic_nodes = {"chat": {"model": "default"}}
        tool = SubAgentTaskTool(
            agent_config=config,
            allowed_subagents=["gen_sql", "explore"],
            parent_node_name="gen_sql",
        )
        types = tool._get_available_types()
        assert "gen_sql" not in types
        assert "explore" in types


# ── _inherit_pending_input_queue ───────────────────────────────────


class TestInheritPendingInputQueue:
    @pytest.mark.asyncio
    async def test_execute_node_wires_the_queue_into_the_sub_agent(self, task_tool, tmp_path):
        """The call site, against a real node rather than a stand-in.

        The unit tests below pin the helper's own logic; this one pins that
        ``_execute_node`` actually calls it, and that ``pending_input_queue`` is
        the attribute a real ``AgenticNode`` exposes — a stub object would agree
        with any name we happened to pick.
        """
        from datus.cli.execution_state import PendingInputQueue

        # ``_resolve_workspace_root`` reads ``project_root``; without a real
        # path the node's filesystem tools fail to set up and log a traceback.
        task_tool.agent_config.project_root = str(tmp_path)
        task_tool.agent_config.workspace_root = str(tmp_path)
        queue = PendingInputQueue()
        task_tool.set_parent_node(SimpleNamespace(pending_input_queue=queue, proxy_tool_patterns=None, session_id=None))

        created = {}

        def _create_and_mute(subagent_type, session_id=None):
            node = task_tool._create_builtin_node(subagent_type, session_id=session_id)

            async def _no_actions(*_args, **_kwargs):
                return
                yield  # pragma: no cover — makes this an async generator

            node.execute_stream_with_interactions = _no_actions
            created["node"] = node
            return node

        task_tool._create_node = _create_and_mute

        await task_tool._execute_node("gen_visual_report", "build a revenue report")

        assert created["node"].pending_input_queue is queue

    def test_shares_the_parents_queue_by_reference(self, task_tool):
        from datus.cli.execution_state import PendingInputQueue

        queue = PendingInputQueue()
        task_tool.set_parent_node(SimpleNamespace(pending_input_queue=queue))
        node = SimpleNamespace(pending_input_queue=None)

        task_tool._inherit_pending_input_queue(node)

        # Reference, not a copy — an insert pushed after the sub-agent started
        # must be visible to the loop that is actually running.
        assert node.pending_input_queue is queue
        queue.push("the chart throws on render")
        assert node.pending_input_queue.drain() == ["the chart throws on render"]

    def test_drain_by_the_subagent_leaves_nothing_for_the_parent(self, task_tool):
        from datus.cli.execution_state import PendingInputQueue

        queue = PendingInputQueue()
        task_tool.set_parent_node(SimpleNamespace(pending_input_queue=queue))
        node = SimpleNamespace(pending_input_queue=None)
        task_tool._inherit_pending_input_queue(node)

        queue.push("fix it")
        assert node.pending_input_queue.drain() == ["fix it"]
        assert queue.drain() == []

    def test_no_parent_leaves_the_node_untouched(self, task_tool):
        node = SimpleNamespace(pending_input_queue=None)
        task_tool._inherit_pending_input_queue(node)
        assert node.pending_input_queue is None

    def test_parent_without_a_queue_leaves_the_node_untouched(self, task_tool):
        task_tool.set_parent_node(SimpleNamespace(pending_input_queue=None))
        node = SimpleNamespace(pending_input_queue=None)
        task_tool._inherit_pending_input_queue(node)
        assert node.pending_input_queue is None

    def test_parent_missing_the_attribute_is_tolerated(self, task_tool):
        task_tool.set_parent_node(SimpleNamespace())
        node = SimpleNamespace(pending_input_queue=None)
        task_tool._inherit_pending_input_queue(node)
        assert node.pending_input_queue is None


# ── _resolve_node_type ─────────────────────────────────────────────


@pytest.mark.ci
class TestResolveNodeType:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("type_field", ["node_class", "type"])
    async def test_task_rejects_unknown_configured_type(self, task_tool, mock_agent_config, type_field):
        mock_agent_config.agentic_nodes["custom_agent"] = {type_field: "unknown_type"}

        result = await task_tool.task(type="custom_agent", prompt="Analyze sales", description="Sales")

        assert result.success == 0
        assert "Unknown subagent type 'unknown_type' configured for 'custom_agent'" in result.error

    def test_gen_sql_with_config(self, task_tool):
        """gen_sql resolves to TYPE_GEN_SQL using config key."""
        node_type, node_name = task_tool._resolve_node_type("gen_sql")
        assert node_type == NodeType.TYPE_GEN_SQL
        assert node_name == "gen_sql"

    def test_gen_sql_without_config(self):
        """gen_sql falls back to TYPE_GEN_SQL with default name."""
        config = Mock(spec=AgentConfig)
        config.agentic_nodes = {}
        tool = SubAgentTaskTool(agent_config=config)
        node_type, node_name = tool._resolve_node_type("gen_sql")
        assert node_type == NodeType.TYPE_GEN_SQL
        assert node_name == "gen_sql"

    def test_custom_type_gen_sql_class(self, task_tool):
        """Custom type with node_class=gen_sql maps to TYPE_GEN_SQL."""
        node_type, node_name = task_tool._resolve_node_type("sales_analyst")
        assert node_type == NodeType.TYPE_GEN_SQL
        assert node_name == "sales_analyst"

    def test_unknown_type_raises(self, task_tool):
        """Unknown type raises ValueError."""
        with pytest.raises(ValueError, match="Unknown subagent type"):
            task_tool._resolve_node_type("nonexistent")

    def test_gen_visual_report_resolves(self, task_tool):
        """gen_visual_report must be registered alongside other built-in subagents.

        Regression test for the bug where the chat agent enumerated
        gen_visual_report in available types (via SYS_SUB_AGENTS) but the
        task tool had no NODE_CLASS_MAP / description / factory entry,
        causing the LLM to report it as 'unavailable'.
        """
        node_type, node_name = task_tool._resolve_node_type("gen_visual_report")
        assert node_type == NodeType.TYPE_GEN_VISUAL_REPORT
        assert node_name == "gen_visual_report"
        assert NODE_CLASS_MAP["gen_visual_report"] == NodeType.TYPE_GEN_VISUAL_REPORT
        assert "gen_visual_report" in BUILTIN_SUBAGENT_DESCRIPTIONS

    def test_ask_metrics_resolves(self, task_tool):
        node_type, node_name = task_tool._resolve_node_type("ask_metrics")

        assert node_type == NodeType.TYPE_ASK_METRICS
        assert node_name == "ask_metrics"

    def test_decision_trials_resolve_names_before_delegation(self, task_tool):
        description = BUILTIN_SUBAGENT_DESCRIPTIONS["decision_analysis"]
        assert "authorized read-only lookups" in description
        assert "never guess IDs or default to all" in description
        assert description in task_tool.available_tools()[0].description

    def test_semantic_modeling_description_is_advertised(self, task_tool):
        semantic_description = BUILTIN_SUBAGENT_DESCRIPTIONS["semantic_modeling"]
        assert "Dosi" in semantic_description
        assert "SQL file path" in semantic_description
        assert "one independent semantic model per task call" in semantic_description
        assert "exact existing target or a distinct proposed model name" in semantic_description
        assert "even when multiple models share a domain" in semantic_description
        assert "Preserve the requested dataset and metric scope" in semantic_description
        assembled_description = task_tool.available_tools()[0].description
        assert semantic_description in assembled_description

    def test_gen_visual_report_constructs_and_builds_input(self, task_tool, tmp_path):
        """Mirror of ``test_gen_visual_dashboard_constructs_and_builds_input``
        for the report subagent — ``_create_builtin_node`` + the
        matching ``_build_node_input`` branch must produce the right
        node class and input dataclass. The mapping-level
        ``test_gen_visual_report_resolves`` check above won't catch
        constructor signature drift or an input-builder branch
        returning the wrong type.
        """
        from datus.agent.node.gen_visual_report_agentic_node import GenVisualReportAgenticNode
        from datus.schemas.gen_visual_report_models import GenVisualReportNodeInput

        task_tool.agent_config.workspace_root = str(tmp_path)

        node = task_tool._create_builtin_node("gen_visual_report")
        assert isinstance(node, GenVisualReportAgenticNode), f"factory returned wrong type: {type(node).__name__}"
        assert node.configured_node_name == "gen_visual_report"
        assert node.NODE_NAME == "gen_visual_report"
        assert node.ARTIFACT_KIND == "report"
        assert node.execution_mode == "interactive"

        prompt = "produce a quarterly revenue report"
        node_input = task_tool._build_node_input(node, prompt)
        assert isinstance(node_input, GenVisualReportNodeInput), (
            f"input builder returned wrong type: {type(node_input).__name__}"
        )
        assert node_input.user_message == prompt
        # The ``database`` context field denotes a physical database, not a datasource, so the
        # builder must not stuff the datasource name ("test_db") into it; it stays unset.
        assert node_input.database is None

    def test_gen_visual_report_resumes_session_id(self, task_tool):
        """gen_visual_report resumes like every other subagent type.

        ``BaseVisualArtifactAgenticNode.__init__`` gained ``session_id``
        in #869; asserting the id survives construction catches both a
        regression to the old hard rejection and a silent drop (which
        would mint a fresh id here).
        """
        session_id = "gen_visual_report_session_778a0c01"
        node = task_tool._create_builtin_node("gen_visual_report", session_id=session_id)
        assert node.session_id == session_id

    def test_gen_visual_dashboard_resolves(self, task_tool):
        """gen_visual_dashboard must be registered alongside the other visual subagent.

        Mirrors :meth:`test_gen_visual_report_resolves` — the dashboard subagent
        is enumerated in ``SYS_SUB_AGENTS`` and exposed via the chat agent's
        task tool, so missing entries in NODE_CLASS_MAP / descriptions /
        factory cause the LLM to report it as 'unavailable'.
        """
        node_type, node_name = task_tool._resolve_node_type("gen_visual_dashboard")
        assert node_type == NodeType.TYPE_GEN_VISUAL_DASHBOARD
        assert node_name == "gen_visual_dashboard"
        assert NODE_CLASS_MAP["gen_visual_dashboard"] == NodeType.TYPE_GEN_VISUAL_DASHBOARD
        assert "gen_visual_dashboard" in BUILTIN_SUBAGENT_DESCRIPTIONS

    def test_gen_visual_dashboard_constructs_and_builds_input(self, task_tool, tmp_path):
        """``_create_builtin_node`` and ``_build_node_input`` must wire
        together for gen_visual_dashboard the same way they do for
        every other builtin subagent. The mapping-level assertions in
        :meth:`test_gen_visual_dashboard_resolves` cover registration
        but won't catch a constructor signature drift or an input-
        builder branch that returns the wrong dataclass — both would
        only surface at runtime when the LLM actually invokes the
        subagent.
        """
        from datus.agent.node.gen_visual_dashboard_agentic_node import GenVisualDashboardAgenticNode
        from datus.schemas.gen_visual_dashboard_models import GenVisualDashboardNodeInput

        # ``_setup_filesystem_tools`` reaches for the workspace root;
        # the fixture's bare Mock would otherwise emit a TypeError-noise
        # log line during construction. Setting it to a real path keeps
        # the captured-log output clean for future log-based tests.
        task_tool.agent_config.workspace_root = str(tmp_path)

        node = task_tool._create_builtin_node("gen_visual_dashboard")
        assert isinstance(node, GenVisualDashboardAgenticNode), f"factory returned wrong type: {type(node).__name__}"
        # Both the configured name (used for node_config lookup) and
        # the class-level NODE_NAME / ARTIFACT_KIND constants are
        # load-bearing for the prompt template / artifact dir routing.
        assert node.configured_node_name == "gen_visual_dashboard"
        assert node.NODE_NAME == "gen_visual_dashboard"
        assert node.ARTIFACT_KIND == "dashboard"
        assert node.execution_mode == "interactive"

        # Cross-component contract: feeding the same prompt into
        # ``_build_node_input`` must yield the dashboard-specific
        # input dataclass with the user_message + scoped datasource
        # populated. Hits the ``isinstance(node, GenVisualDashboardAgenticNode)``
        # branch on the input builder side — without this assertion a
        # branch that's only registered but not wired to build input
        # would slip through.
        prompt = "build a dashboard for daily AOV by store"
        node_input = task_tool._build_node_input(node, prompt)
        assert isinstance(node_input, GenVisualDashboardNodeInput), (
            f"input builder returned wrong type: {type(node_input).__name__}"
        )
        assert node_input.user_message == prompt
        # ``database`` denotes a physical database, not a datasource, so the builder leaves it
        # unset rather than stuffing in ``current_datasource`` ("test_db").
        assert node_input.database is None

    def test_gen_visual_dashboard_resumes_session_id(self, task_tool):
        """``task()`` must resume gen_visual_dashboard, not reject it.

        The branch used to raise because the constructor had no
        ``session_id``; #869 added it, so the rejection only broke the
        documented resume contract — ``task()`` hands the caller a
        ``session_id`` and the schema tells it to pass that back.
        Equality (not just non-None) also catches a silent drop.
        """
        session_id = "gen_visual_dashboard_session_75ab230a"
        node = task_tool._create_builtin_node("gen_visual_dashboard", session_id=session_id)
        assert node.session_id == session_id

    def test_resolve_effective_inherits_parent_when_child_empty(self, task_tool):
        parent = MagicMock()
        parent.node_config = {"scoped_context": {"tables": "public.users"}}
        task_tool._parent_node = parent
        # 'sales_analyst' yaml has no scoped_context → child empty → inherit parent
        effective = task_tool._resolve_effective_sub_agent_config("sales_analyst")
        assert isinstance(effective.scoped_context, ScopedContext)
        assert effective.scoped_context.tables == "public.users"

    def test_resolve_effective_accepts_parent_scoped_context_instance(self, task_tool):
        from datus.schemas.agent_models import ScopedContext

        parent = MagicMock()
        parent.node_config = {"scoped_context": ScopedContext(tables="public.orders")}
        task_tool._parent_node = parent
        effective = task_tool._resolve_effective_sub_agent_config("sales_analyst")
        assert effective.scoped_context.tables == "public.orders"

    def test_resolve_effective_no_parent_returns_child_only(self, task_tool):
        # No parent → child config drives everything; sales_analyst has no scope → empty
        task_tool._parent_node = None
        effective = task_tool._resolve_effective_sub_agent_config("sales_analyst")
        assert effective.scoped_context is None or effective.scoped_context.is_empty

    def test_resolve_effective_child_overrides_parent(self, task_tool, mock_agent_config):
        # Add a child with its own scoped_context to the agentic_nodes fixture
        mock_agent_config.agentic_nodes["scoped_child"] = {
            "model": "default",
            "node_class": "gen_sql",
            "scoped_context": {"tables": "public.products"},
        }
        parent = MagicMock()
        parent.node_config = {"scoped_context": {"tables": "public.users"}}
        task_tool._parent_node = parent
        effective = task_tool._resolve_effective_sub_agent_config("scoped_child")
        # Whole-segment override: child wins
        assert effective.scoped_context.tables == "public.products"

    def test_resolve_inherited_memory_returns_parent_for_chat(self, task_tool):
        """Built-in child + chat parent → inherit chat's memory."""
        parent = MagicMock()
        parent.get_node_name.return_value = "chat"
        task_tool._parent_node = parent
        assert task_tool._resolve_inherited_memory_node("gen_sql") == "chat"

    def test_resolve_inherited_memory_returns_parent_for_custom_subagent(self, task_tool):
        """Built-in child + custom subagent parent → inherit custom's memory."""
        parent = MagicMock()
        parent.get_node_name.return_value = "sales_analyst"
        task_tool._parent_node = parent
        # custom parent owns its own memory node → child inherits it
        assert task_tool._resolve_inherited_memory_node("gen_sql") == "sales_analyst"

    def test_resolve_inherited_memory_returns_none_for_feedback(self, task_tool):
        """feedback has its own caller-memory mechanism; never inherit via this path."""
        parent = MagicMock()
        parent.get_node_name.return_value = "chat"
        task_tool._parent_node = parent
        assert task_tool._resolve_inherited_memory_node("feedback") is None

    def test_resolve_inherited_memory_custom_child_inherits_parent(self, task_tool):
        """Every sub-agent (including custom ones) inlines the parent's memory
        read-only when run via task — sub-agents never write memory."""
        parent = MagicMock()
        parent.get_node_name.return_value = "chat"
        task_tool._parent_node = parent
        assert task_tool._resolve_inherited_memory_node("sales_analyst") == "chat"

    def test_resolve_inherited_memory_returns_none_when_no_parent(self, task_tool):
        task_tool._parent_node = None
        assert task_tool._resolve_inherited_memory_node("gen_sql") is None

    def test_resolve_inherited_memory_resolves_builtin_parent_to_chat(self, task_tool):
        """A built-in parent owns no memory of its own — as a main agent it uses
        the shared ``chat`` memory, so its sub-agents inherit ``chat``."""
        parent = MagicMock()
        parent.get_node_name.return_value = "gen_visual_report"
        task_tool._parent_node = parent
        assert task_tool._resolve_inherited_memory_node("gen_sql") == "chat"

    def test_resolve_inherited_memory_swallows_parent_exceptions(self, task_tool):
        """If the parent's get_node_name() raises, fall back to no inheritance."""
        parent = MagicMock()
        parent.get_node_name.side_effect = RuntimeError("parent broken")
        task_tool._parent_node = parent
        assert task_tool._resolve_inherited_memory_node("gen_sql") is None

    def test_node_class_map_coverage(self):
        """NODE_CLASS_MAP contains exactly the expected key→NodeType mappings."""
        expected_map = {
            "decision_analysis": NodeType.TYPE_DECISION_ANALYSIS,
            "gen_sql": NodeType.TYPE_GEN_SQL,
            "chat": NodeType.TYPE_CHAT,
            "ask_metrics": NodeType.TYPE_ASK_METRICS,
            "ontology_analyst": NodeType.TYPE_ONTOLOGY_ANALYST,
            "gen_visual_report": NodeType.TYPE_GEN_VISUAL_REPORT,
            "gen_visual_dashboard": NodeType.TYPE_GEN_VISUAL_DASHBOARD,
            "semantic": NodeType.TYPE_SEMANTIC,
            "sql_summary": NodeType.TYPE_SQL_SUMMARY,
            "explore": NodeType.TYPE_EXPLORE,
            "gen_table": NodeType.TYPE_GEN_TABLE,
            "gen_job": NodeType.TYPE_GEN_JOB,
            "gen_skill": NodeType.TYPE_GEN_SKILL,
        }
        assert set(NODE_CLASS_MAP.keys()) == set(expected_map.keys()), (
            f"NODE_CLASS_MAP keys differ: got {set(NODE_CLASS_MAP.keys())}"
        )
        for key, expected_value in expected_map.items():
            assert NODE_CLASS_MAP[key] == expected_value, f"Wrong mapping for key '{key}'"


# ── _build_task_description ────────────────────────────────────────


@pytest.mark.ci
class TestBuildTaskDescription:
    def test_starts_with_required_call_contract(self, task_tool):
        desc = task_tool._build_task_description()
        assert desc.startswith("Required call contract:")
        assert "Every task tool call MUST include `type`, `prompt`, and `description`." in desc
        assert "`type` MUST be exactly one name from the Available types below" in desc
        assert 'task(type="<available type>"' in desc

    def test_contains_all_types(self, task_tool):
        desc = task_tool._build_task_description()
        assert "gen_sql" in desc
        assert "sales_analyst" in desc

    def test_contains_guidelines(self, task_tool):
        desc = task_tool._build_task_description()
        assert "Guidelines" in desc

    def test_description_defers_routing_to_parent(self, task_tool):
        desc = task_tool._build_task_description()
        assert "Follow your own system prompt's delegation principles" in desc
        assert "Match a bounded task to the current capability descriptions" in desc
        assert "existing name resolves to a plugin implementation" in desc

    @pytest.mark.parametrize("allowed", [["explore"], ["sales_analyst"]])
    def test_restricted_description_does_not_advertise_unavailable_agents(self, mock_agent_config, allowed):
        tool = SubAgentTaskTool(mock_agent_config, allowed_subagents=allowed, parent_node_name="gen_sql")
        desc = tool.available_tools()[0].description

        assert tool._get_available_types() == allowed
        assert f"- {allowed[0]}:" in desc
        assert "gen_sql" not in desc
        assert "gen_table" not in desc
        assert "ask_metrics" not in desc
        assert "session_id MUST be reused with the SAME 'type'" in desc

    def test_standalone_gen_sql_only_describes_its_explore_delegate(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        node = GenSQLAgenticNode(
            node_id="standalone_sql_routing",
            description="Generate SQL with exploration support",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )
        tool = node.sub_agent_task_tool
        assert tool._get_available_types() == ["explore"]
        desc = tool.available_tools()[0].description
        assert "- explore:" in desc
        assert "gen_sql" not in desc
        assert "Chat routing priority" not in node._get_system_prompt()

    def test_contains_custom_description(self, task_tool):
        desc = task_tool._build_task_description()
        assert "Sales data specialist" in desc

    def test_explore_description_contains_directions(self, mock_agent_config):
        """Describe Explore's scope and limits even when it is the only delegate."""
        tool = SubAgentTaskTool(mock_agent_config, allowed_subagents=["explore"])
        desc = tool.available_tools()[0].description
        assert "Schema+Sample" in desc
        assert "Knowledge" in desc
        assert "File" in desc
        assert "no separate hidden knowledge store" in desc
        assert "no semantic-layer metric execution tools (list_metrics, get_metric, query_metrics)" in desc
        assert "no built-in tools to run Bash or Python or write files" in desc
        assert "Ordinary data questions and focused lookups can stay in the current agent" in desc
        assert "Returns JSON with {response, tokens_used}." in desc

    def test_explore_description_contains_prompt_examples(self, task_tool):
        """Explore description includes prompt examples for each direction."""
        desc = BUILTIN_SUBAGENT_DESCRIPTIONS["explore"]
        assert desc in task_tool._build_task_description()
        assert desc.count("Prompt example:") == 3
        assert "Prompt example: 'Find indexed reference SQL and related definitions" in desc

    def test_guidelines_bound_parallel_explore(self, task_tool):
        """Small tasks stay focused; parallel discovery requires independent needs."""
        desc = task_tool._build_task_description()
        assert "Start with one focused task" in desc
        assert "split independent necessary subtasks only when needed" in desc

    def test_migration_subagent_removed(self, task_tool):
        """Migration has been merged into gen_job — it should no longer be a standalone type."""
        desc = task_tool._build_task_description()
        # The literal subagent name 'migration' should not appear as a bullet entry
        assert "- migration:" not in desc

    def test_gen_job_description_mentions_cross_database_migration(self, task_tool):
        """Parent ChatAgenticNode routes to gen_job for migration — description must carry the signal."""
        desc = task_tool._build_task_description()
        # Pin the exact routing keywords the description commits to so the
        # parent agent's routing LLM has a deterministic match.
        haystack = desc.lower()
        assert "gen_job" in haystack
        assert "migration" in haystack
        assert "cross-database migration" in haystack


# ── node creation (fresh per invocation) ──────────────────────────


@pytest.mark.ci
class TestNodeCreation:
    def test_always_creates_fresh_node(self, task_tool):
        """Each call to _create_node returns a distinct new instance (no caching).

        Uses "explore" because it is in NODE_CLASS_MAP but NOT in SYS_SUB_AGENTS,
        so it goes through the Node.new_instance factory path.
        """
        node_a = Mock(name="node_a")
        node_b = Mock(name="node_b")

        with patch("datus.agent.node.node.Node.new_instance", side_effect=[node_a, node_b]):
            node1 = task_tool._create_node("explore")
            node2 = task_tool._create_node("explore")

        assert node1 is not node2
        assert node1 is node_a
        assert node2 is node_b


# ── permission profile inheritance ─────────────────────────────────


def _child(execution_mode="interactive", profile="normal"):
    node = Mock(name="child")
    node.execution_mode = execution_mode
    node.node_id = "task_explore_abc"
    manager = MagicMock()
    manager.active_profile = profile
    node.permission_manager = manager
    return node


def _parent(profile="dangerous"):
    node = Mock(name="parent")
    manager = MagicMock()
    manager.active_profile = profile
    node.permission_manager = manager
    return node


class TestSubagentInheritsPermissionProfile:
    """A per-request permission_mode lives on the parent node's manager only.

    The child is built from the shared AgentConfig, so without an explicit
    copy it starts on the server default — and a user who asked for
    ``dangerous`` gets permission prompts the moment the work moves into a
    subagent.
    """

    def test_child_runs_under_the_parent_profile(self, task_tool):
        child = _child(profile="normal")
        task_tool.set_parent_node(_parent(profile="dangerous"))

        with patch("datus.agent.node.node.Node.new_instance", return_value=child):
            task_tool._create_node("explore")

        child.permission_manager.switch_profile.assert_called_once()
        assert child.permission_manager.switch_profile.call_args[0][0] == "dangerous"

    def test_nothing_to_copy_without_a_parent(self, task_tool):
        child = _child(profile="normal")

        with patch("datus.agent.node.node.Node.new_instance", return_value=child):
            task_tool._create_node("explore")

        child.permission_manager.switch_profile.assert_not_called()

    def test_leaves_a_workflow_child_alone(self, task_tool):
        """Workflow nodes force ``dangerous`` by design — narrowing them here
        would quietly change what unattended flows are allowed to do."""
        child = _child(execution_mode="workflow", profile="dangerous")
        task_tool.set_parent_node(_parent(profile="normal"))

        with patch("datus.agent.node.node.Node.new_instance", return_value=child):
            task_tool._create_node("explore")

        child.permission_manager.switch_profile.assert_not_called()

    def test_skips_a_child_already_on_that_profile(self, task_tool):
        child = _child(profile="dangerous")
        task_tool.set_parent_node(_parent(profile="dangerous"))

        with patch("datus.agent.node.node.Node.new_instance", return_value=child):
            task_tool._create_node("explore")

        child.permission_manager.switch_profile.assert_not_called()

    def test_builtin_subagents_inherit_too(self, task_tool):
        # gen_table-style builtins take the non-standard constructor path,
        # which is the one the DDL confirmation card came out of.
        # Name the builtin explicitly: SYS_SUB_AGENTS is a set, and some members
        # (decision_analysis) take the standard Node.new_instance path instead.
        assert "gen_table" in SYS_SUB_AGENTS
        child = _child(profile="normal")
        task_tool.set_parent_node(_parent(profile="dangerous"))

        with patch.object(task_tool, "_create_builtin_node", return_value=child):
            node = task_tool._create_node("gen_table")

        assert node is child
        child.permission_manager.switch_profile.assert_called_once()
        assert child.permission_manager.switch_profile.call_args[0][0] == "dangerous"


# ── _build_node_input ──────────────────────────────────────────────


@pytest.mark.ci
class TestBuildNodeInput:
    def test_gen_sql_node_input(self, task_tool):
        """GenSQLAgenticNode gets GenSQLNodeInput."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.schemas.gen_sql_agentic_node_models import GenSQLNodeInput

        # Create a mock that is an instance of GenSQLAgenticNode
        mock_node = Mock(spec=GenSQLAgenticNode)
        mock_node.type = NodeType.TYPE_GEN_SQL

        result = task_tool._build_node_input(mock_node, "Show all users")

        assert isinstance(result, GenSQLNodeInput)
        assert result.user_message == "Show all users"
        assert result.database is None

    def test_ask_metrics_node_input(self, task_tool):
        from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode
        from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeInput

        mock_node = Mock(spec=AskMetricsAgenticNode)
        result = task_tool._build_node_input(mock_node, "Show revenue by month")

        assert isinstance(result, AskMetricsNodeInput)
        assert result.user_message == "Show revenue by month"
        assert result.database is None


# ── _convert_to_func_result ───────────────────────────────────────


@pytest.mark.ci
class TestConvertToFuncResult:
    def test_sql_result(self, task_tool):
        """GenSQLNodeResult with sql key."""
        output = {"sql": "SELECT 1", "response": "test query", "tokens_used": 100}
        result = task_tool._convert_to_func_result(output)
        assert result.success == 1
        assert result.result["sql"] == "SELECT 1"
        assert result.result["response"] == "test query"
        assert result.result["tokens_used"] == 100

    def test_generic_result(self, task_tool):
        """Result without sql key."""
        output = {"response": "Here is the answer", "tokens_used": 50}
        result = task_tool._convert_to_func_result(output)
        assert result.success == 1
        assert result.result["response"] == "Here is the answer"
        assert result.result["tokens_used"] == 50

    def test_none_output(self, task_tool):
        """None output returns error."""
        result = task_tool._convert_to_func_result(None)
        assert result.success == 0
        assert "No result" in result.error

    def test_empty_dict(self, task_tool):
        """Empty dict returns error."""
        result = task_tool._convert_to_func_result({})
        assert result.success == 0

    def test_content_fallback(self, task_tool):
        """Falls back to 'content' key when no 'response'."""
        output = {"content": "Some content", "tokens_used": 0}
        result = task_tool._convert_to_func_result(output)
        assert result.success == 1
        assert result.result["response"] == "Some content"

    @pytest.mark.parametrize("plan_path", [None, ".datus/semantic-model-plans/sales/semantic-model-plan.json"])
    def test_semantic_modeling_failure_preserves_blocker_contract(self, task_tool, plan_path):
        from datus.schemas.semantic_agentic_node_models import SemanticModelingNodeResult

        output = SemanticModelingNodeResult(
            success=False,
            error="Multiple semantic models remain plausible.",
            status="blocked",
            blocker_code="semantic_model_selection_required",
            response="Choose the intended semantic model.",
            tokens_used=73,
            plan_path=plan_path,
        ).model_dump()

        result = task_tool._convert_to_func_result(
            output,
            session_id="semantic_modeling_session_blocked01",
        )

        assert result.success == 0
        assert result.error == "Multiple semantic models remain plausible."
        assert result.result == {
            "status": "blocked",
            "blocker_code": "semantic_model_selection_required",
            "skip_reason": None,
            "response": "Choose the intended semantic model.",
            "semantic_models": [],
            "tokens_used": 73,
            "business_validation": [],
            "session_id": "semantic_modeling_session_blocked01",
            **({"plan_path": plan_path} if plan_path is not None else {}),
        }

    def test_configurable_failure_timestamps_are_serializable_without_changing_the_child_trace(self, task_tool):
        timestamp = datetime(2026, 11, 23, 8, 52, 43)
        output = {
            "success": False,
            "error": "Subagent failed.",
            "action_history": [{"end_time": timestamp}],
            "plan_path": None,
        }

        result = task_tool._convert_to_func_result(output, configurable=True)

        assert result.result["action_history"] == [{"end_time": "2026-11-23T08:52:43"}]
        assert "plan_path" not in result.result
        assert output["action_history"] == [{"end_time": timestamp}]

    def test_markdown_report_result(self, task_tool):
        output = {"response": "Metric answer", "markdown_report": "## Metric answer", "tokens_used": 25}

        result = task_tool._convert_to_func_result(output, session_id="ask-metrics-session")

        assert result.success == 1
        assert result.result == {
            "response": "Metric answer",
            "markdown_report": "## Metric answer",
            "tokens_used": 25,
            "session_id": "ask-metrics-session",
        }

    def test_rendered_report_preserves_finalization_error(self, task_tool):
        from datus.schemas.gen_visual_report_models import GenVisualReportNodeResult

        report = GenVisualReportNodeResult(
            success=True,
            response="The rendered report is ready; analysis could not be finalized.",
            report_slug="schools",
            app_jsx_path="reports/schools/render/app.jsx",
            finalize_warnings=["Analysis is incomplete."],
            finalize_error="Analysis schema validation failed.",
        )

        result = task_tool._convert_to_func_result(report.model_dump(), session_id="report-session")

        assert result.success == 1
        assert result.result["report_slug"] == "schools"
        assert result.result["app_jsx_path"] == "reports/schools/render/app.jsx"
        assert result.result["finalize_warnings"] == ["Analysis is incomplete."]
        assert result.result["finalize_error"] == "Analysis schema validation failed."

    def test_visual_dashboard_result_preserves_documented_fields(self, task_tool):
        """``GenVisualDashboardNodeResult.model_dump()`` carries
        ``dashboard_slug``, ``app_jsx_path``, ``render_file_count``,
        ``template_count`` flat at the top level (no
        ``dashboard_result`` envelope — that key belongs to the legacy
        ``gen_dashboard`` node). The conversion must preserve every
        field the parent LLM is told to expect via
        ``BUILTIN_SUBAGENT_DESCRIPTIONS["gen_visual_dashboard"]``.
        """
        # Shape mirrors ``GenVisualDashboardNodeResult(...).model_dump()``
        # — only the documented + load-bearing fields are inlined here
        # so a regression that adds a new field to the model doesn't
        # spuriously fail this test.
        output = {
            "success": True,
            "response": "Dashboard built.",
            "dashboard_slug": "aov_weekly",
            "app_jsx_path": "dashboards/aov_weekly/render/app.jsx",
            "render_file_count": 4,
            "template_count": 3,
            "tokens_used": 12345,
            "artifact_kind": "dashboard",
            "artifact_mode": "new",
            "name": "AOV Weekly Trend",
        }
        result = task_tool._convert_to_func_result(output)
        assert result.success == 1
        # Every documented field present + non-discarded.
        assert result.result["response"] == "Dashboard built."
        assert result.result["dashboard_slug"] == "aov_weekly"
        assert result.result["app_jsx_path"] == "dashboards/aov_weekly/render/app.jsx"
        assert result.result["render_file_count"] == 4
        assert result.result["template_count"] == 3
        assert result.result["tokens_used"] == 12345

    def test_visual_dashboard_result_preserves_none_slug_on_partial_run(self, task_tool):
        """When the dashboard run failed before binding, the model
        emits ``dashboard_slug=None`` (still a populated key). The
        conversion must keep that explicit None rather than fall
        through to the generic envelope — otherwise the parent LLM
        can't tell "the subagent kind ran but didn't bind" apart from
        "the subagent kind wasn't even invoked"."""
        output = {
            "success": False,
            "response": "Failed before binding an artifact.",
            "dashboard_slug": None,
            "app_jsx_path": None,
            "render_file_count": 0,
            "template_count": 0,
            "tokens_used": 42,
        }
        # The branch fires regardless of the ``success`` flag because
        # the early ``output.get("success") is False`` check intercepts
        # explicit failures. For partial-runs where the result model
        # was constructed with ``success=True`` but bindings still
        # None, the same branch handles it.
        # We simulate the partial-success case by removing the
        # explicit-failure signal.
        partial = dict(output, success=True)
        result = task_tool._convert_to_func_result(partial)
        assert result.success == 1
        # ``dashboard_slug`` key present with None — operators / parent
        # LLM can disambiguate "ran but no artifact" from missing-key.
        assert "dashboard_slug" in result.result
        assert result.result["dashboard_slug"] is None
        assert result.result["render_file_count"] == 0
        assert result.result["template_count"] == 0


@pytest.mark.acceptance
class TestSubAgentTaskAcceptance:
    """Deterministic custom subagent discovery and delegation contract."""

    @pytest.mark.asyncio
    async def test_custom_subagent_discovery_scope_and_delegation(self, task_tool):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        parent = MagicMock()
        parent.node_config = {"scoped_context": {"tables": "public.orders"}}
        parent.get_node_name.return_value = "chat"
        parent.proxy_tool_patterns = []
        parent.tool_channel = None
        # A chat parent carries no bound physical database, so the delegated subagent must
        # inherit nothing here (contrast TestSubagentInheritsParentDatabase, where a DB-bound
        # parent does propagate). Pin these so the auto-MagicMock attributes don't masquerade
        # as a real database.
        parent.input.database = None
        parent.input.catalog = None
        parent.input.db_schema = None
        parent.db_func_tool = None
        task_tool._parent_node = parent

        assert "sales_analyst" in task_tool._get_available_types()
        node_type, node_name = task_tool._resolve_node_type("sales_analyst")
        assert node_type == NodeType.TYPE_GEN_SQL
        assert node_name == "sales_analyst"

        effective = task_tool._resolve_effective_sub_agent_config("sales_analyst")
        assert effective.scoped_context.tables == "public.orders"

        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.role = ActionRole.ASSISTANT
        mock_action.output = {
            "response": "Sales report is ready",
            "sql": "SELECT SUM(amount) FROM sales",
            "tokens_used": 42,
            "success": True,
        }
        mock_node = Mock(spec=GenSQLAgenticNode)
        mock_node.type = NodeType.TYPE_GEN_SQL
        mock_node.session_id = "sales_session_1"

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node) as create_node:
            result = await task_tool.task(type="sales_analyst", prompt="Summarize sales")

        assert result.success == 1
        assert result.result["response"] == "Sales report is ready"
        assert result.result["sql"] == "SELECT SUM(amount) FROM sales"
        create_node.assert_called_once_with("sales_analyst", session_id=None)
        assert mock_node.input.user_message == "Summarize sales"
        assert mock_node.input.database is None


# ── task execution ─────────────────────────────────────────────────


@pytest.mark.ci
class TestTaskExecution:
    @pytest.mark.asyncio
    async def test_execute_gen_sql_success(self, task_tool):
        """Successful gen_sql execution through node."""
        # Create mock action with SUCCESS status and GenSQLNodeResult-like output
        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.role = ActionRole.TOOL
        mock_action.output = {
            "sql": "SELECT 1",
            "response": "test query",
            "tokens_used": 100,
            "success": True,
        }

        mock_node = MagicMock(aclose=AsyncMock())

        # Make execute_stream an async generator
        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql", prompt="Show all users")

        assert result.success == 1
        assert result.result["sql"] == "SELECT 1"
        assert result.result["tokens_used"] == 100

    @pytest.mark.asyncio
    async def test_execute_unknown_type(self, task_tool):
        result = await task_tool.task(type="nonexistent", prompt="test")
        assert result.success == 0
        assert "disallowed subagent type" in result.error
        # repr of the offending value is included so hidden characters become visible
        assert "'nonexistent'" in result.error

    @pytest.mark.asyncio
    async def test_execute_type_with_whitespace_is_normalized(self, task_tool):
        """LLM sometimes emits ``" gen_sql "`` — _execute_node must strip before matching."""
        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.role = ActionRole.TOOL
        mock_action.output = {"sql": "SELECT 1", "response": "ok", "tokens_used": 1, "success": True}

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node) as create:
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="  gen_sql\n", prompt="test")

        assert result.success == 1
        # The normalized (stripped) type is what gets passed to _create_node.
        create.assert_called_once_with("gen_sql", session_id=None)

    @pytest.mark.asyncio
    async def test_execute_type_with_quotes_is_normalized(self, task_tool):
        """LLM sometimes wraps the type in quotes — outer quotes must be stripped."""
        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.role = ActionRole.TOOL
        mock_action.output = {"sql": "SELECT 1", "response": "ok", "tokens_used": 1, "success": True}

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node) as create:
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type='"gen_sql"', prompt="test")

        assert result.success == 1
        create.assert_called_once_with("gen_sql", session_id=None)

    @pytest.mark.asyncio
    async def test_execute_missing_type(self, task_tool):
        result = await task_tool.task(type="", prompt="test")
        assert result.success == 0
        assert "Missing required parameter: type" in result.error
        assert "Retry task() with all required arguments" in result.error
        assert "sales_analyst" in result.error
        assert 'task(type="gen_sql"' in result.error

    @pytest.mark.asyncio
    async def test_execute_missing_type_when_no_subagents_are_available(self, mock_agent_config):
        task_tool = SubAgentTaskTool(agent_config=mock_agent_config, allowed_subagents=[])

        result = await task_tool.task(type="", prompt="test")

        assert result.success == 0
        assert "Missing required parameter: type" in result.error
        assert "No subagent types are currently available" in result.error
        assert "Update the subagent allowlist or agent configuration" in result.error
        assert "Example:" not in result.error

    @pytest.mark.asyncio
    async def test_execute_missing_prompt(self, task_tool):
        result = await task_tool.task(type="gen_sql", prompt="")
        assert result.success == 0
        assert "Missing required parameter: prompt" in result.error
        assert "Retry task() with all required arguments" in result.error
        assert "Available types" in result.error
        assert 'prompt="<task or question>"' in result.error

    @pytest.mark.asyncio
    async def test_execute_custom_subagent(self, task_tool):
        """Custom subagent type executes through node."""
        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.role = ActionRole.ASSISTANT
        mock_action.output = {"response": "Sales report", "tokens_used": 50, "success": True}

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="sales_analyst", prompt="Show sales")

        assert result.success == 1
        assert result.result["response"] == "Sales report"

    @pytest.mark.asyncio
    async def test_execute_error_handling(self, task_tool):
        """Node exception is caught and returned as error."""
        with patch.object(task_tool, "_create_node", side_effect=RuntimeError("Node init error")):
            result = await task_tool.task(type="gen_sql", prompt="test")

        assert result.success == 0
        assert "Task execution failed" in result.error

    @pytest.mark.asyncio
    async def test_execute_no_successful_output(self, task_tool):
        """When stream yields no successful actions, returns error."""
        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.PROCESSING
        mock_action.role = ActionRole.ASSISTANT
        mock_action.output = None

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql", prompt="test")

        assert result.success == 0
        assert "No result" in result.error


# ── ActionBus integration ──────────────────────────────────────────


@pytest.mark.ci
class TestActionBusIntegration:
    def test_set_action_bus(self, task_tool):
        """set_action_bus stores the bus reference."""
        from datus.schemas.action_bus import ActionBus

        bus = ActionBus()
        task_tool.set_action_bus(bus)
        assert task_tool._action_bus is bus

    @pytest.mark.asyncio
    async def test_actions_forwarded_to_bus(self, task_tool):
        """Child actions are copied into action_bus with depth=1."""
        from datus.schemas.action_bus import ActionBus
        from datus.schemas.action_history import ActionRole

        bus = ActionBus()
        task_tool.set_action_bus(bus)

        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.output = {"sql": "SELECT 1", "response": "ok", "tokens_used": 10}
        mock_action.depth = 0
        mock_action.parent_action_id = None
        mock_action.role = ActionRole.TOOL  # Non-USER role so it's forwarded
        mock_action.action_type = "tool_call"

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql", prompt="test")

        assert result.success == 1
        # Forwarded action should be in the bus with depth=1
        forwarded = bus._queue.get_nowait()
        assert forwarded.depth == 1
        assert forwarded is not mock_action
        assert mock_action.depth == 0

    @pytest.mark.asyncio
    async def test_forwarding_preserves_child_history_for_token_accounting(self, task_tool):
        """Parent-bus nesting must not hide usage from the child result."""
        from datus.agent.node.agentic_node import AgenticNode
        from datus.schemas.action_bus import ActionBus

        bus = ActionBus()
        task_tool.set_action_bus(bus)

        mock_node = MagicMock(aclose=AsyncMock())
        mock_node.session_id = None

        async def mock_stream(
            action_history_manager: ActionHistoryManager,
        ) -> AsyncGenerator[ActionHistory, None]:
            user_action = ActionHistory.create_action(
                role=ActionRole.USER,
                action_type="gen_sql_request",
                messages="User request",
                input_data={},
                status=ActionStatus.SUCCESS,
            )
            action_history_manager.add_action(user_action)
            yield user_action

            model_action = ActionHistory.create_action(
                role=ActionRole.ASSISTANT,
                action_type="assistant_message",
                messages="Model response",
                input_data={},
                output_data={"content": "done", "usage": {"total_tokens": 12603}},
                status=ActionStatus.SUCCESS,
            )
            action_history_manager.add_action(model_action)
            yield model_action

            tokens_used = AgenticNode._extract_total_tokens(action_history_manager.get_actions())
            final_action = ActionHistory.create_action(
                role=ActionRole.ASSISTANT,
                action_type="gen_sql_response",
                messages="Completed",
                input_data={},
                output_data={
                    "sql": "SELECT 1",
                    "response": "ok",
                    "tokens_used": tokens_used,
                },
                status=ActionStatus.SUCCESS,
            )
            action_history_manager.add_action(final_action)
            yield final_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql", prompt="test")

        assert result.success == 1
        assert result.result["tokens_used"] == 12603

    @pytest.mark.asyncio
    async def test_actions_have_parent_action_id(self, task_tool):
        """When call_id is provided, child actions get parent_action_id."""
        from datus.schemas.action_bus import ActionBus
        from datus.schemas.action_history import ActionRole

        bus = ActionBus()
        task_tool.set_action_bus(bus)

        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.output = {"sql": "SELECT 1", "response": "ok", "tokens_used": 10}
        mock_action.depth = 0
        mock_action.parent_action_id = None
        mock_action.role = ActionRole.TOOL  # Non-USER role so it's forwarded
        mock_action.action_type = "tool_call"

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql", prompt="test", call_id="parent_call_123")

        assert result.success == 1
        # Forwarded action should have parent_action_id
        forwarded = bus._queue.get_nowait()
        assert forwarded.parent_action_id == "parent_call_123"

    @pytest.mark.asyncio
    async def test_no_bus_no_error(self, task_tool):
        """Without action_bus, execution still works (no forwarding)."""
        assert task_tool._action_bus is None

        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.role = ActionRole.TOOL
        mock_action.output = {"sql": "SELECT 1", "response": "ok", "tokens_used": 10}

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql", prompt="test")

        assert result.success == 1


# ── InteractionBroker pass-through ─────────────────────────────────


@pytest.mark.ci
class TestInteractionBrokerPassthrough:
    def test_set_interaction_broker(self, task_tool):
        """set_interaction_broker stores the broker reference."""
        from datus.cli.execution_state import InteractionBroker

        broker = InteractionBroker()
        task_tool.set_interaction_broker(broker)
        assert task_tool._interaction_broker is broker

    def test_inject_broker_updates_node(self, task_tool):
        """_inject_broker replaces the node's interaction_broker."""
        from datus.cli.execution_state import InteractionBroker

        parent_broker = InteractionBroker()
        node = MagicMock()
        node.interaction_broker = InteractionBroker()  # original broker
        node.hooks = None
        node.permission_hooks = None
        node.plan_hooks = None

        task_tool._inject_broker(node, parent_broker)
        assert node.interaction_broker is parent_broker

    def test_inject_broker_updates_hooks(self, task_tool):
        """_inject_broker updates broker on hooks (e.g. PermissionHooks)."""
        from datus.cli.execution_state import InteractionBroker

        parent_broker = InteractionBroker()
        original_broker = InteractionBroker()

        # Use spec to limit attributes — prevents false positive on hooks_list
        mock_hooks = Mock(spec=["broker"])
        mock_hooks.broker = original_broker

        mock_perm_hooks = Mock(spec=["broker"])
        mock_perm_hooks.broker = original_broker

        node = MagicMock()
        node.interaction_broker = original_broker
        node.hooks = mock_hooks
        node.permission_hooks = mock_perm_hooks
        node.plan_hooks = None

        task_tool._inject_broker(node, parent_broker)

        assert node.interaction_broker is parent_broker
        assert mock_hooks.broker is parent_broker
        assert mock_perm_hooks.broker is parent_broker

    def test_inject_broker_updates_composite_hooks(self, task_tool):
        """_inject_broker updates broker inside CompositeHooks."""
        from datus.cli.execution_state import InteractionBroker

        parent_broker = InteractionBroker()
        original_broker = InteractionBroker()

        inner_hook_1 = Mock()
        inner_hook_1.broker = original_broker
        inner_hook_2 = Mock()
        inner_hook_2.broker = original_broker

        composite = Mock()
        composite.broker = original_broker
        composite.hooks_list = [inner_hook_1, inner_hook_2]

        node = MagicMock()
        node.interaction_broker = original_broker
        node.hooks = composite
        node.permission_hooks = None
        node.plan_hooks = None

        task_tool._inject_broker(node, parent_broker)

        assert inner_hook_1.broker is parent_broker
        assert inner_hook_2.broker is parent_broker

    @pytest.mark.asyncio
    async def test_with_broker_uses_execute_stream(self, task_tool):
        """When broker is injected, _execute_node calls execute_stream (not
        _with_interactions) so the injected broker is not dual-consumed — but it
        wraps the call in the node's own ``action_bus.merge`` so hook-enqueued
        actions (e.g. ``token_usage``) are still surfaced to the parent."""
        from datus.cli.execution_state import InteractionBroker
        from datus.schemas.action_bus import ActionBus

        parent_broker = InteractionBroker()
        task_tool.set_interaction_broker(parent_broker)

        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.role = ActionRole.TOOL
        mock_action.output = {"sql": "SELECT 1", "response": "ok", "tokens_used": 10}

        mock_node = MagicMock(aclose=AsyncMock())
        # Real ActionBus so the merge path yields the primary stream (and would
        # surface any bus.put() items).
        mock_node.action_bus = ActionBus()

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream = mock_stream
        # execute_stream_with_interactions should NOT be called
        mock_node.execute_stream_with_interactions = MagicMock(side_effect=AssertionError("should not be called"))

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql", prompt="test")

        assert result.success == 1
        assert result.result["sql"] == "SELECT 1"

    @pytest.mark.asyncio
    async def test_with_broker_surfaces_bus_enqueued_token_usage(self, task_tool):
        """A sub-agent ``token_usage`` action delivered via ``action_bus.put``
        (the TokenUsageHook path) must be forwarded to the parent ActionBus with
        depth=1 — the regression that left the pinned-header counter at 0."""
        from datus.cli.execution_state import InteractionBroker
        from datus.schemas.action_bus import ActionBus

        task_tool.set_interaction_broker(InteractionBroker())
        parent_bus = ActionBus()
        task_tool.set_action_bus(parent_bus)
        forwarded: list = []
        parent_bus.put = lambda action: forwarded.append(action)

        final_action = ActionHistory.create_action(
            role=ActionRole.ASSISTANT,
            action_type="gen_sql_response",
            messages="Completed",
            input_data={},
            output_data={"response": "ok", "tokens_used": 12603},
            status=ActionStatus.SUCCESS,
        )

        usage_action = ActionHistory.create_action(
            role=ActionRole.ASSISTANT,
            action_type="token_usage",
            messages="Token usage update",
            input_data={},
            output_data={"cumulative": {"total_tokens": 12603, "cached_tokens": 8192}},
            status=ActionStatus.SUCCESS,
        )

        node_bus = ActionBus()
        mock_node = MagicMock(aclose=AsyncMock())
        mock_node.action_bus = node_bus

        async def mock_stream(ahm):
            # Hook delivers token_usage via the node's bus mid-stream.
            node_bus.put(usage_action)
            yield final_action

        mock_node.execute_stream = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                await task_tool.task(type="gen_sql", prompt="test")

        # The token_usage action reached the parent bus, tagged depth=1.
        usage_forwarded = [a for a in forwarded if getattr(a, "action_type", None) == "token_usage"]
        assert usage_forwarded, "sub-agent token_usage was not forwarded to the parent bus"
        assert usage_forwarded[0].depth == 1

    @pytest.mark.asyncio
    async def test_without_broker_uses_execute_stream_with_interactions(self, task_tool):
        """Without broker, _execute_node falls back to execute_stream_with_interactions."""
        assert task_tool._interaction_broker is None

        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.role = ActionRole.TOOL
        mock_action.output = {"sql": "SELECT 1", "response": "ok", "tokens_used": 10}

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream
        # execute_stream should NOT be called
        mock_node.execute_stream = MagicMock(side_effect=AssertionError("should not be called"))

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql", prompt="test")

        assert result.success == 1

    @pytest.mark.asyncio
    async def test_broker_injected_into_node(self, task_tool):
        """When parent broker is set, _execute_node injects it into the created node."""
        from datus.cli.execution_state import InteractionBroker

        parent_broker = InteractionBroker()
        task_tool.set_interaction_broker(parent_broker)

        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.role = ActionRole.ASSISTANT
        mock_action.output = {"response": "ok", "tokens_used": 0}

        injected_broker = None

        from datus.schemas.action_bus import ActionBus

        mock_node = MagicMock(aclose=AsyncMock())
        mock_node.hooks = None
        mock_node.permission_hooks = None
        mock_node.plan_hooks = None
        mock_node.action_bus = ActionBus()

        async def mock_stream(ahm):
            nonlocal injected_broker
            injected_broker = mock_node.interaction_broker
            yield mock_action

        mock_node.execute_stream = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                await task_tool.task(type="gen_sql", prompt="test")

        assert injected_broker is parent_broker


# ── SQL file storage result conversion ─────────────────────────────


@pytest.mark.ci
class TestConvertToFuncResultFileStorage:
    """Tests for _convert_to_func_result with file-based SQL results."""

    def test_file_based_sql_result(self, task_tool):
        """Result with sql_file_path returns file-based format."""
        output = {
            "sql_file_path": "sql/session_1/task_1.sql",
            "sql_preview": "SELECT a\nFROM users\n-- ... (55 more lines)",
            "response": "Generated complex query",
            "tokens_used": 200,
        }
        result = task_tool._convert_to_func_result(output)
        assert result.success == 1
        assert result.result["sql_file_path"] == "sql/session_1/task_1.sql"
        assert result.result["sql_preview"] == output["sql_preview"]
        assert result.result["response"] == "Generated complex query"
        assert result.result["tokens_used"] == 200
        assert "sql" not in result.result
        assert "sql_diff" not in result.result

    def test_file_based_sql_result_with_diff(self, task_tool):
        """Result with sql_file_path and sql_diff includes diff."""
        output = {
            "sql_file_path": "sql/session_1/task_1.sql",
            "sql_preview": "SELECT a, b\nFROM users",
            "sql_diff": "--- a/query.sql\n+++ b/query.sql\n@@ -1 +1 @@\n-SELECT a\n+SELECT a, b",
            "response": "Modified query",
            "tokens_used": 150,
        }
        result = task_tool._convert_to_func_result(output)
        assert result.success == 1
        assert result.result["sql_file_path"] == "sql/session_1/task_1.sql"
        assert result.result["sql_diff"] == output["sql_diff"]

    def test_inline_sql_still_works(self, task_tool):
        """Short SQL still returns inline format (backward compatible)."""
        output = {"sql": "SELECT 1", "response": "simple query", "tokens_used": 50}
        result = task_tool._convert_to_func_result(output)
        assert result.success == 1
        assert result.result["sql"] == "SELECT 1"
        assert "sql_file_path" not in result.result

    def test_file_path_takes_priority_over_sql(self, task_tool):
        """When both sql_file_path and sql are present, file path wins."""
        output = {
            "sql": "SELECT full query...",
            "sql_file_path": "sql/session_1/task_1.sql",
            "sql_preview": "SELECT ...",
            "response": "query",
            "tokens_used": 100,
        }
        result = task_tool._convert_to_func_result(output)
        assert result.success == 1
        assert "sql_file_path" in result.result
        assert "sql" not in result.result


@pytest.mark.ci
class TestBuildTaskDescriptionFileStorage:
    """Tests for updated _build_task_description with file storage info."""

    def test_description_mentions_file_path(self, task_tool):
        desc = task_tool._build_task_description()
        assert "sql_file_path" in desc

    def test_description_mentions_read_file(self, task_tool):
        desc = task_tool._build_task_description()
        assert "read_file" in desc

    def test_description_mentions_diff(self, task_tool):
        desc = task_tool._build_task_description()
        assert "diff" in desc.lower()


# ── Built-in subagent: _get_available_types ────────────────────────


@pytest.mark.ci
class TestGetAvailableTypesBuiltIn:
    def test_includes_all_builtin_types(self, task_tool):
        """Only visible built-ins appear for Dosi."""
        types = task_tool._get_available_types()
        assert HIDDEN_SYS_SUB_AGENTS.isdisjoint(types)
        for name in SYS_SUB_AGENTS:
            if name in HIDDEN_SYS_SUB_AGENTS or name in CONDITIONAL_SYS_SUB_AGENTS:
                continue
            assert name in types, f"{name} not found in available types"

    def test_no_duplicates(self, task_tool):
        """No duplicates even if builtin names appear in agentic_nodes."""
        types = task_tool._get_available_types()
        assert len(types) == len(set(types))

    def test_no_duplicates_when_in_agentic_nodes(self):
        """Builtin types in agentic_nodes are not duplicated."""
        config = Mock(spec=AgentConfig)
        config.agentic_nodes = {
            "chat": {"model": "default"},
            "gen_sql_summary": {"model": "default", "node_class": "sql_summary"},
        }
        tool = SubAgentTaskTool(agent_config=config)
        types = tool._get_available_types()
        assert types.count("gen_sql_summary") == 1

    def test_builtin_types_sorted(self, task_tool):
        """Built-in types appear in sorted order after gen_sql (excluding 'feedback',
        which is not task()-delegatable)."""
        types = task_tool._get_available_types()
        builtin_in_list = [t for t in types if t in SYS_SUB_AGENTS]
        expected = sorted(SYS_SUB_AGENTS - HIDDEN_SYS_SUB_AGENTS - CONDITIONAL_SYS_SUB_AGENTS)
        assert builtin_in_list == expected


@pytest.mark.ci
class TestOntologyAnalystOffering:
    """ontology_analyst refuses to run without an ontology, so it is offered only where one exists."""

    @staticmethod
    def _tool(tmp_path, datasource="flights_db"):
        from datus.utils.path_manager import DatusPathManager

        config = Mock(spec=AgentConfig)
        config.current_datasource = datasource
        config.agentic_nodes = {}
        config.path_manager = DatusPathManager(datus_home=tmp_path / "home", project_root=tmp_path / "project")
        models_dir = config.path_manager.semantic_models_dir / datasource
        models_dir.mkdir(parents=True, exist_ok=True)
        (models_dir / "aviation.yaml").write_text("version: 0.2.0.dev0\nname: aviation\ndatasets: []\n")
        return SubAgentTaskTool(agent_config=config), config.path_manager.ontology_dir

    @staticmethod
    def _write_group(ontology_dir, datasource, mapping_name="aviation-aviation.mapping.yaml"):
        """aviation.ontology.yaml plus a mapping onto ``semantic_models/<datasource>/aviation.yaml``."""
        ontology_dir.mkdir(parents=True, exist_ok=True)
        (ontology_dir / "aviation.ontology.yaml").write_text("version: 0.2.0.dev0\nname: Aviation\nontology: []\n")
        (ontology_dir / mapping_name).write_text(
            "version: 0.2.0.dev0\nname: m\n"
            "ontology_ref: {name: Aviation, iri: ./aviation.ontology.yaml}\n"
            f"semantic_model_ref: {{name: aviation, iri: ../semantic_models/{datasource}/aviation.yaml}}\n"
            "concept_mappings: []\n"
        )

    def test_not_offered_without_ontology_dir(self, tmp_path):
        tool, _ = self._tool(tmp_path)
        types = tool._get_available_types()
        assert "ontology_analyst" not in types
        assert "- ontology_analyst:" not in tool._build_task_description()

    def test_not_offered_without_a_mapping(self, tmp_path):
        tool, ontology_dir = self._tool(tmp_path)
        ontology_dir.mkdir(parents=True)
        (ontology_dir / "README.txt").write_text("not an ontology")
        # An ontology alone binds no model: a mapping does.
        (ontology_dir / "aviation.yaml").write_text("version: 0.2.0.dev0\nname: Aviation\nontology: []\n")
        assert "ontology_analyst" not in tool._get_available_types()

    def test_offered_when_a_mapping_binds_a_model_of_the_datasource(self, tmp_path):
        tool, ontology_dir = self._tool(tmp_path)
        self._write_group(ontology_dir, "flights_db")
        types = tool._get_available_types()
        assert "ontology_analyst" in types
        assert BUILTIN_SUBAGENT_DESCRIPTIONS["ontology_analyst"] in tool._build_task_description()

    def test_a_mapping_onto_another_datasource_does_not_count(self, tmp_path):
        tool, _ = self._tool(tmp_path, datasource="flights_db")
        _, ontology_dir = self._tool(tmp_path, datasource="other_db")
        self._write_group(ontology_dir, "other_db")
        assert "ontology_analyst" not in tool._get_available_types()

    def test_one_ontology_mapped_onto_two_datasources_is_offered_for_both(self, tmp_path):
        flights, ontology_dir = self._tool(tmp_path, datasource="flights_db")
        other, _ = self._tool(tmp_path, datasource="other_db")
        self._write_group(ontology_dir, "flights_db", "aviation-flights.mapping.yaml")
        self._write_group(ontology_dir, "other_db", "aviation-other.mapping.yaml")
        assert "ontology_analyst" in flights._get_available_types()
        assert "ontology_analyst" in other._get_available_types()


# ── Built-in subagent: _resolve_node_type ──────────────────────────


@pytest.mark.ci
class TestResolveNodeTypeBuiltIn:
    def test_gen_sql_summary(self, task_tool):
        node_type, node_name = task_tool._resolve_node_type("gen_sql_summary")
        assert node_type == NodeType.TYPE_SQL_SUMMARY
        assert node_name == "gen_sql_summary"

    def test_gen_table(self, task_tool):
        node_type, node_name = task_tool._resolve_node_type("gen_table")
        assert node_type == NodeType.TYPE_GEN_TABLE
        assert node_name == "gen_table"


# ── Built-in subagent: _create_builtin_node ────────────────────────


@pytest.mark.ci
class TestCreateBuiltinNode:
    @patch("datus.agent.node.sql_summary_agentic_node.SqlSummaryAgenticNode.__init__", return_value=None)
    def test_gen_sql_summary(self, mock_init, task_tool):
        task_tool._create_builtin_node("gen_sql_summary")
        mock_init.assert_called_once_with(
            node_name="gen_sql_summary",
            agent_config=task_tool.agent_config,
            execution_mode="interactive",
            is_subagent=True,
            session_id=None,
        )

    @patch("datus.agent.node.gen_table_agentic_node.GenTableAgenticNode.__init__", return_value=None)
    def test_gen_table(self, mock_init, task_tool):
        from unittest.mock import ANY

        task_tool._create_builtin_node("gen_table")
        mock_init.assert_called_once_with(
            agent_config=task_tool.agent_config,
            execution_mode="interactive",
            node_id=ANY,
            is_subagent=True,
            session_id=None,
        )

    @patch("datus.agent.node.gen_job_agentic_node.GenJobAgenticNode.__init__", return_value=None)
    def test_gen_job(self, mock_init, task_tool):
        task_tool._create_builtin_node("gen_job")
        mock_init.assert_called_once_with(
            agent_config=task_tool.agent_config,
            execution_mode="interactive",
            is_subagent=True,
            session_id=None,
        )

    def test_unknown_builtin_raises(self, task_tool):
        with pytest.raises(ValueError, match="Unknown builtin subagent type"):
            task_tool._create_builtin_node("nonexistent")

    def test_create_node_delegates_to_builtin(self, task_tool):
        """_create_node delegates to _create_builtin_node for SYS_SUB_AGENTS."""
        with patch.object(task_tool, "_create_builtin_node", return_value=Mock()) as mock_builtin:
            task_tool._create_node("semantic_modeling")
            mock_builtin.assert_called_once_with("semantic_modeling", session_id=None)

    def test_create_node_custom_passes_is_subagent_true(self, task_tool):
        """Custom agents must receive ``is_subagent=True`` via Node.new_instance.

        This enforces 2-level depth at the source: the child never constructs a
        SubAgentTaskTool, so there is nothing to strip post-construction.
        """
        with patch("datus.agent.node.node.Node.new_instance", return_value=Mock()) as mock_new_instance:
            task_tool._create_node("sales_analyst")

        mock_new_instance.assert_called_once()
        call_kwargs = mock_new_instance.call_args.kwargs
        assert call_kwargs["is_subagent"] is True
        assert call_kwargs["node_name"] == "sales_analyst"


# ── _resolve_execution_mode ─────────────────────────────────────────


@pytest.mark.ci
class TestResolveExecutionMode:
    def test_returns_interactive_when_no_parent(self, task_tool):
        assert task_tool._parent_node is None
        assert task_tool._resolve_execution_mode() == "interactive"

    def test_returns_parent_mode_workflow(self, task_tool):
        parent = Mock()
        parent.execution_mode = "workflow"
        task_tool.set_parent_node(parent)
        assert task_tool._resolve_execution_mode() == "workflow"

    def test_returns_parent_mode_interactive(self, task_tool):
        parent = Mock()
        parent.execution_mode = "interactive"
        task_tool.set_parent_node(parent)
        assert task_tool._resolve_execution_mode() == "interactive"

    def test_returns_interactive_when_parent_has_no_execution_mode(self, task_tool):
        parent = Mock(spec=[])  # no attributes
        task_tool._parent_node = parent
        assert task_tool._resolve_execution_mode() == "interactive"

    def test_returns_interactive_for_invalid_mode(self, task_tool):
        parent = Mock()
        parent.execution_mode = "unknown_mode"
        task_tool.set_parent_node(parent)
        assert task_tool._resolve_execution_mode() == "interactive"


@pytest.mark.ci
class TestBuiltinNodeInheritsExecutionMode:
    """Verify _create_builtin_node passes parent's execution_mode to subagent constructors."""

    @pytest.mark.parametrize(
        "subagent_type,init_path",
        [
            (
                "semantic_modeling",
                "datus.agent.node.semantic_modeling_agentic_node.SemanticModelingAgenticNode.__init__",
            ),
            ("gen_sql_summary", "datus.agent.node.sql_summary_agentic_node.SqlSummaryAgenticNode.__init__"),
            ("gen_table", "datus.agent.node.gen_table_agentic_node.GenTableAgenticNode.__init__"),
        ],
    )
    def test_builtin_node_uses_workflow_mode(self, task_tool, subagent_type, init_path):
        parent = Mock()
        parent.execution_mode = "workflow"
        task_tool.set_parent_node(parent)

        with patch(init_path, return_value=None) as mock_init:
            task_tool._create_builtin_node(subagent_type)
            call_kwargs = mock_init.call_args[1]
            assert call_kwargs["execution_mode"] == "workflow"

    @pytest.mark.parametrize(
        "subagent_type,init_path",
        [
            ("gen_sql", "datus.agent.node.gen_sql_agentic_node.GenSQLAgenticNode.__init__"),
            ("ask_metrics", "datus.agent.node.ask_metrics_agentic_node.AskMetricsAgenticNode.__init__"),
            (
                "gen_visual_report",
                "datus.agent.node.gen_visual_report_agentic_node.GenVisualReportAgenticNode.__init__",
            ),
            ("gen_skill", "datus.agent.node.gen_skill_agentic_node.SkillCreatorAgenticNode.__init__"),
        ],
    )
    def test_builtin_node_with_extra_params_uses_workflow_mode(self, task_tool, subagent_type, init_path):
        parent = Mock()
        parent.execution_mode = "workflow"
        task_tool.set_parent_node(parent)

        with patch(init_path, return_value=None) as mock_init:
            task_tool._create_builtin_node(subagent_type)
            call_kwargs = mock_init.call_args[1]
            assert call_kwargs["execution_mode"] == "workflow"


# ── Built-in subagent: _build_node_input ───────────────────────────


@pytest.mark.ci
class TestBuildNodeInputBuiltIn:
    def test_semantic_modeling_node_input(self, task_tool):
        from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
        from datus.schemas.semantic_agentic_node_models import SemanticNodeInput

        mock_node = Mock(spec=SemanticModelingAgenticNode)
        result = task_tool._build_node_input(mock_node, "orders table")
        assert isinstance(result, SemanticNodeInput)
        assert result.user_message == "orders table"
        assert result.database is None

    def test_semantic_modeling_node_receives_raw_task_and_inherited_at_context(self, task_tool):
        from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
        from datus.schemas.node_models import ReferenceSql
        from datus.schemas.semantic_agentic_node_models import SemanticNodeInput

        parent = MagicMock()
        parent.input = SemanticNodeInput(
            user_message="Generate metrics",
            reference_sql=[ReferenceSql(name="example", sql="SELECT SUM(amount) FROM finance.payments")],
        )
        task_tool.set_parent_node(parent)

        mock_node = Mock(spec=SemanticModelingAgenticNode)
        result = task_tool._build_node_input(mock_node, "Create the prerequisite model")

        assert result.user_message == "Create the prerequisite model"
        assert result.reference_sql == parent.input.reference_sql

    def test_sql_summary_node_input(self, task_tool):
        from datus.agent.node.sql_summary_agentic_node import SqlSummaryAgenticNode
        from datus.schemas.sql_summary_agentic_node_models import SqlSummaryNodeInput

        mock_node = Mock(spec=SqlSummaryAgenticNode)
        result = task_tool._build_node_input(mock_node, "SELECT * FROM users")
        assert isinstance(result, SqlSummaryNodeInput)
        assert result.user_message == "SELECT * FROM users"
        assert result.database is None

    def test_gen_table_node_input(self, task_tool):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode
        from datus.schemas.semantic_agentic_node_models import SemanticNodeInput

        mock_node = Mock(spec=GenTableAgenticNode)
        result = task_tool._build_node_input(mock_node, "Create wide table from orders and customers")
        assert isinstance(result, SemanticNodeInput)
        assert result.user_message == "Create wide table from orders and customers"
        assert result.database is None

    def test_ask_metrics_node_input(self, task_tool):
        from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode
        from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeInput

        mock_node = Mock(spec=AskMetricsAgenticNode)
        result = task_tool._build_node_input(mock_node, "Show active users")

        assert isinstance(result, AskMetricsNodeInput)
        assert result.user_message == "Show active users"
        assert result.database is None


# ── Built-in subagent: _build_task_description ─────────────────────


@pytest.mark.ci
class TestBuildTaskDescriptionBuiltIn:
    def test_contains_all_builtin_types(self, task_tool):
        desc = task_tool._build_task_description()
        for name in HIDDEN_SYS_SUB_AGENTS:
            assert name not in desc
        for name in task_tool._get_available_types():
            assert f"- {name}:" in desc, f"{name} not found in task description"

    def test_contains_builtin_descriptions(self, task_tool):
        desc = task_tool._build_task_description()
        for name, builtin_desc in BUILTIN_SUBAGENT_DESCRIPTIONS.items():
            if name in CONDITIONAL_SYS_SUB_AGENTS:
                continue
            assert builtin_desc in desc, f"Description for {name} not found"

    def test_does_not_inject_chat_platform_routing(self, task_tool):
        desc = task_tool._build_task_description()
        assert "Scheduling and external BI operations use installed plugins directly" not in desc
        assert "never retired scheduler/gen_dashboard task types" not in desc

    def test_semantic_modeling_description_content(self, task_tool):
        desc = task_tool._build_task_description()
        assert "semantic model" in desc.lower()
        assert "semantic_models" in desc

    def test_gen_sql_summary_description_content(self, task_tool):
        desc = task_tool._build_task_description()
        assert "sql_summary_file" in desc


# ── Built-in subagent: _convert_to_func_result ────────────────────


@pytest.mark.ci
class TestConvertToFuncResultBuiltIn:
    def test_semantic_models_result(self, task_tool):
        output = {
            "response": "Generated 2 models",
            "semantic_models": ["models/orders.yml", "models/customers.yml"],
            "tokens_used": 500,
        }
        result = task_tool._convert_to_func_result(output)
        assert result.success == 1
        assert result.result["semantic_models"] == ["models/orders.yml", "models/customers.yml"]
        assert result.result["response"] == "Generated 2 models"
        assert result.result["tokens_used"] == 500

    def test_semantic_models_empty_list(self, task_tool):
        output = {
            "response": "No models generated",
            "semantic_models": [],
            "tokens_used": 100,
        }
        result = task_tool._convert_to_func_result(output)
        assert result.success == 1
        assert result.result["semantic_models"] == []

    def test_semantic_modeling_success_preserves_outcome(self, task_tool):
        output = {
            "response": "The request is not a metric.",
            "semantic_models": [],
            "tokens_used": 100,
            "status": "skipped",
            "skip_reason": "not_a_metric",
        }

        result = task_tool._convert_to_func_result(output)

        assert result.success == 1
        assert result.result["status"] == "skipped"
        assert result.result["skip_reason"] == "not_a_metric"

    def test_sql_summary_file_result(self, task_tool):
        output = {
            "response": "Summarized query",
            "sql_summary_file": "knowledge/summaries/query_001.yml",
            "scope_reference": '@Sql Sales."Quarterly Revenue".total',
            "tokens_used": 300,
        }
        result = task_tool._convert_to_func_result(output)
        assert result.success == 1
        assert result.result["sql_summary_file"] == "knowledge/summaries/query_001.yml"
        assert result.result["scope_reference"] == '@Sql Sales."Quarterly Revenue".total'
        assert result.result["response"] == "Summarized query"

    def test_sql_file_path_takes_priority_over_semantic_models(self, task_tool):
        """sql_file_path still takes priority (checked first)."""
        output = {
            "sql_file_path": "sql/session/task.sql",
            "sql_preview": "SELECT ...",
            "semantic_models": ["models/x.yml"],
            "response": "test",
            "tokens_used": 100,
        }
        result = task_tool._convert_to_func_result(output)
        assert "sql_file_path" in result.result
        assert "semantic_models" not in result.result


# ── Built-in subagent: end-to-end task execution ──────────────────


@pytest.mark.ci
class TestTaskExecutionBuiltIn:
    @pytest.mark.asyncio
    async def test_execute_semantic_modeling(self, task_tool):
        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.role = ActionRole.ASSISTANT
        mock_action.output = {
            "response": "Generated semantic model for orders",
            "semantic_models": ["models/orders.yml"],
            "tokens_used": 400,
        }

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="semantic_modeling", prompt="orders table")

        assert result.success == 1
        assert result.result["semantic_models"] == ["models/orders.yml"]
        assert result.result["tokens_used"] == 400

    @pytest.mark.asyncio
    async def test_execute_gen_sql_summary(self, task_tool):
        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.role = ActionRole.ASSISTANT
        mock_action.output = {
            "response": "SQL summarized",
            "sql_summary_file": "knowledge/summaries/query_001.yml",
            "tokens_used": 250,
        }

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql_summary", prompt="SELECT * FROM users WHERE active = 1")

        assert result.success == 1
        assert result.result["sql_summary_file"] == "knowledge/summaries/query_001.yml"


# ── SubAgent complete action ──────────────────────────────────────


@pytest.mark.ci
class TestCompleteAction:
    """Tests for the subagent_complete action emitted by _execute_node."""

    @pytest.mark.asyncio
    async def test_complete_action_emitted_on_success(self, task_tool):
        """After a successful stream, the bus contains a subagent_complete action."""
        from datus.schemas.action_bus import ActionBus

        bus = ActionBus()
        task_tool.set_action_bus(bus)

        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.output = {"sql": "SELECT 1", "response": "ok", "tokens_used": 10}
        mock_action.depth = 0
        mock_action.parent_action_id = None
        mock_action.role = ActionRole.TOOL
        mock_action.action_type = "tool_call"

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                await task_tool.task(type="gen_sql", prompt="test", call_id="call_123")

        # Collect all actions from the bus
        actions = []
        while not bus._queue.empty():
            actions.append(bus._queue.get_nowait())

        complete_actions = [a for a in actions if a.action_type == SUBAGENT_COMPLETE_ACTION_TYPE]
        assert len(complete_actions) == 1
        assert complete_actions[0].status == ActionStatus.SUCCESS
        assert complete_actions[0].parent_action_id == "call_123"
        assert complete_actions[0].depth == 1

    @pytest.mark.asyncio
    async def test_complete_action_emitted_on_failure(self, task_tool):
        """When the stream raises an exception, a FAILED complete action is still emitted."""
        from datus.schemas.action_bus import ActionBus

        bus = ActionBus()
        task_tool.set_action_bus(bus)

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield Mock(
                spec=ActionHistory,
                status=ActionStatus.PROCESSING,
                output=None,
                depth=0,
                parent_action_id=None,
                role=ActionRole.TOOL,
                action_type="tool_call",
            )
            raise RuntimeError("Stream error")

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql", prompt="test", call_id="call_fail")

        assert result.success == 0

        # Collect all actions from the bus
        actions = []
        while not bus._queue.empty():
            actions.append(bus._queue.get_nowait())

        complete_actions = [a for a in actions if a.action_type == SUBAGENT_COMPLETE_ACTION_TYPE]
        assert len(complete_actions) == 1
        assert complete_actions[0].status == ActionStatus.FAILED
        assert complete_actions[0].parent_action_id == "call_fail"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "description,error_code",
        [("Build the market asset model", "MODEL_NOT_FOUND"), (None, None)],
    )
    async def test_failed_subagent_names_the_step_in_tool_result_and_sse(self, task_tool, description, error_code):
        from datus.api.services.action_sse_converter import action_to_sse_event
        from datus.schemas.action_bus import ActionBus

        bus = ActionBus()
        task_tool.set_action_bus(bus)
        detail = "Could not prepare the semantic model. JSON is empty."
        output = {"success": False, "error": detail}
        if error_code:
            output["error_code"] = error_code
        child_error = ActionHistory.create_action(
            role=ActionRole.ASSISTANT,
            action_type="error",
            messages=detail,
            input_data=None,
            status=ActionStatus.FAILED,
            output_data=output,
        )
        node = _build_persistent_mock_node(
            node_name="semantic_modeling", session_id_to_assign="semantic_modeling_session_asset"
        )

        async def stream(_history):
            yield child_error

        node.execute_stream_with_interactions = stream
        with (
            patch.object(task_tool, "_create_node", return_value=node),
            patch.object(task_tool, "_build_node_input", return_value=Mock()),
        ):
            result = await task_tool.task(
                type="semantic_modeling", prompt="Build it", description=description, call_id="call_asset"
            )

        label = description or "semantic_modeling"
        assert result.success == 0
        assert result.error == f"{label} failed. {detail}"
        assert result.result["task_description"] == label
        assert result.result["session_id"] == "semantic_modeling_session_asset"
        assert child_error.output["error"] == detail

        forwarded = bus._queue.get_nowait()
        assert forwarded.parent_action_id == "call_asset"
        assert action_to_sse_event(forwarded, 1, "child") is None
        completion = bus._queue.get_nowait()
        assert completion.status == ActionStatus.FAILED
        assert completion.output["error"] == result.error

        tool_result = ActionHistory.create_action(
            role=ActionRole.TOOL,
            action_type="task",
            status=ActionStatus.FAILED,
            messages="",
            input_data={"function_name": "task", "arguments": {"description": description}},
            output_data=result.model_dump(),
        )
        tool_result.action_id = "complete_call_asset"
        event = action_to_sse_event(tool_result, 2, "task-result")
        card, notice = event.data.payload.content
        assert card.type == "call-tool-result"
        assert card.payload["callToolId"] == "call_asset"
        assert card.payload["error"] == result.error
        assert notice.type == "error"
        expected = {"content": result.error}
        if error_code:
            expected["errorCode"] = error_code
        assert notice.payload == expected

    @pytest.mark.asyncio
    async def test_complete_action_metadata(self, task_tool):
        """The complete action output contains subagent_type and tool_count."""
        from datus.schemas.action_bus import ActionBus

        bus = ActionBus()
        task_tool.set_action_bus(bus)

        # Two TOOL actions to count
        tool_action_1 = Mock(spec=ActionHistory)
        tool_action_1.status = ActionStatus.SUCCESS
        tool_action_1.output = None
        tool_action_1.depth = 0
        tool_action_1.parent_action_id = None
        tool_action_1.role = ActionRole.TOOL
        tool_action_1.action_type = "describe_table"

        tool_action_2 = Mock(spec=ActionHistory)
        tool_action_2.status = ActionStatus.SUCCESS
        tool_action_2.output = {"sql": "SELECT 1", "response": "ok", "tokens_used": 10}
        tool_action_2.depth = 0
        tool_action_2.parent_action_id = None
        tool_action_2.role = ActionRole.TOOL
        tool_action_2.action_type = "read_query"

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield tool_action_1
            yield tool_action_2

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                await task_tool.task(type="gen_sql", prompt="test", call_id="call_meta")

        # Collect all actions from the bus
        actions = []
        while not bus._queue.empty():
            actions.append(bus._queue.get_nowait())

        complete_actions = [a for a in actions if a.action_type == SUBAGENT_COMPLETE_ACTION_TYPE]
        assert len(complete_actions) == 1
        assert complete_actions[0].output["subagent_type"] == "gen_sql"
        assert complete_actions[0].output["tool_count"] == 2


# ── Description parameter ────────────────────────────────────────


@pytest.mark.ci
class TestDescriptionParameter:
    """Tests for the optional 'description' parameter on the task tool."""

    def test_schema_contains_description_property(self, task_tool):
        """Schema includes a 'description' property."""
        tools = task_tool.available_tools()
        schema = tools[0].params_json_schema
        assert "description" in schema["properties"]
        assert schema["properties"]["description"]["type"] == "string"

    def test_description_is_required(self, task_tool):
        """'description' IS in the required list."""
        tools = task_tool.available_tools()
        schema = tools[0].params_json_schema
        assert "description" in schema["required"]

    @pytest.mark.asyncio
    async def test_description_injected_into_first_user_action(self, task_tool):
        """When description is provided, it is injected into the first USER action's input."""
        from datus.schemas.action_bus import ActionBus

        bus = ActionBus()
        task_tool.set_action_bus(bus)

        user_action = Mock(spec=ActionHistory)
        user_action.role = ActionRole.USER
        user_action.status = ActionStatus.SUCCESS
        user_action.output = None
        user_action.depth = 0
        user_action.parent_action_id = None
        user_action.action_type = "user_message"
        user_action.input = {}
        user_action.messages = "Show all users"

        tool_action = Mock(spec=ActionHistory)
        tool_action.role = ActionRole.TOOL
        tool_action.status = ActionStatus.SUCCESS
        tool_action.output = {"sql": "SELECT 1", "response": "ok", "tokens_used": 10}
        tool_action.depth = 0
        tool_action.parent_action_id = None
        tool_action.action_type = "tool_call"

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield user_action
            yield tool_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                await task_tool.task(
                    type="gen_sql", prompt="Show all users", description="List all users from database"
                )

        # The user_action's input should now contain _task_description
        assert user_action.input["_task_description"] == "List all users from database"

    @pytest.mark.asyncio
    async def test_description_not_injected_when_empty(self, task_tool):
        """When description is empty, no _task_description is added."""
        from datus.schemas.action_bus import ActionBus

        bus = ActionBus()
        task_tool.set_action_bus(bus)

        user_action = Mock(spec=ActionHistory)
        user_action.role = ActionRole.USER
        user_action.status = ActionStatus.SUCCESS
        user_action.output = None
        user_action.depth = 0
        user_action.parent_action_id = None
        user_action.action_type = "user_message"
        user_action.input = {}
        user_action.messages = "Show all users"

        tool_action = Mock(spec=ActionHistory)
        tool_action.role = ActionRole.TOOL
        tool_action.status = ActionStatus.SUCCESS
        tool_action.output = {"sql": "SELECT 1", "response": "ok", "tokens_used": 10}
        tool_action.depth = 0
        tool_action.parent_action_id = None
        tool_action.action_type = "tool_call"

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield user_action
            yield tool_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                await task_tool.task(type="gen_sql", prompt="Show all users", description="")

        # No _task_description should be injected
        assert "_task_description" not in user_action.input

    @pytest.mark.asyncio
    async def test_description_only_injected_into_first_user_action(self, task_tool):
        """Description is injected only into the first USER action, not subsequent ones."""
        from datus.schemas.action_bus import ActionBus

        bus = ActionBus()
        task_tool.set_action_bus(bus)

        user_action_1 = Mock(spec=ActionHistory)
        user_action_1.role = ActionRole.USER
        user_action_1.status = ActionStatus.SUCCESS
        user_action_1.output = None
        user_action_1.depth = 0
        user_action_1.parent_action_id = None
        user_action_1.action_type = "user_message"
        user_action_1.input = {}
        user_action_1.messages = "First message"

        user_action_2 = Mock(spec=ActionHistory)
        user_action_2.role = ActionRole.USER
        user_action_2.status = ActionStatus.SUCCESS
        user_action_2.output = None
        user_action_2.depth = 0
        user_action_2.parent_action_id = None
        user_action_2.action_type = "user_message"
        user_action_2.input = {}
        user_action_2.messages = "Second message"

        tool_action = Mock(spec=ActionHistory)
        tool_action.role = ActionRole.TOOL
        tool_action.status = ActionStatus.SUCCESS
        tool_action.output = {"response": "ok", "tokens_used": 10}
        tool_action.depth = 0
        tool_action.parent_action_id = None
        tool_action.action_type = "tool_call"

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield user_action_1
            yield user_action_2
            yield tool_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                await task_tool.task(type="gen_sql", prompt="First message", description="Task goal")

        assert user_action_1.input["_task_description"] == "Task goal"
        assert "_task_description" not in user_action_2.input

    @pytest.mark.asyncio
    async def test_description_injected_when_input_is_none(self, task_tool):
        """When the first USER action has input=None, a dict is created for the description."""
        from datus.schemas.action_bus import ActionBus

        bus = ActionBus()
        task_tool.set_action_bus(bus)

        user_action = Mock(spec=ActionHistory)
        user_action.role = ActionRole.USER
        user_action.status = ActionStatus.SUCCESS
        user_action.output = None
        user_action.depth = 0
        user_action.parent_action_id = None
        user_action.action_type = "user_message"
        user_action.input = None
        user_action.messages = "Show all users"

        tool_action = Mock(spec=ActionHistory)
        tool_action.role = ActionRole.TOOL
        tool_action.status = ActionStatus.SUCCESS
        tool_action.output = {"response": "ok", "tokens_used": 10}
        tool_action.depth = 0
        tool_action.parent_action_id = None
        tool_action.action_type = "tool_call"

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield user_action
            yield tool_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                await task_tool.task(type="gen_sql", prompt="Show all users", description="List users")

        assert user_action.input["_task_description"] == "List users"

    def test_build_task_description_mentions_description_guideline(self, task_tool):
        """The guidelines mention providing a 'description' parameter."""
        desc = task_tool._build_task_description()
        assert "description" in desc.lower()


# ── Proxy tool propagation ─────────────────────────────────────────


@pytest.mark.ci
class TestProxyToolPropagation:
    """Tests for proxy tool config propagation to sub-agent nodes via parent node reference."""

    def test_set_parent_node_stores_reference(self, task_tool):
        """set_parent_node stores the parent node reference."""
        parent_node = MagicMock()
        task_tool.set_parent_node(parent_node)
        assert task_tool._parent_node is parent_node

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "node_name", ["semantic_modeling", "gen_sql_summary", "gen_visual_report", "gen_visual_dashboard", "gen_sql"]
    )
    @pytest.mark.parametrize("tool_name", ["write_file", "edit_file", "delete_file"])
    async def test_web_forwarded_file_call_uses_the_child_executor(self, task_tool, node_name, tool_name):

        from datus.api.services.action_sse_converter import action_to_sse_event
        from datus.schemas.action_bus import ActionBus
        from datus.tools.proxy.tool_result_channel import ToolResultChannel
        from datus.tools.registry.tool_registry import ToolRegistry

        parent = SimpleNamespace(proxy_tool_patterns=[tool_name], tool_channel=ToolResultChannel(), session_id=None)
        task_tool.set_parent_node(parent)
        bus = ActionBus()
        task_tool.set_action_bus(bus)
        original = registered_test_tool(
            name=tool_name,
            description="File operation",
            params_json_schema={"type": "object"},
            on_invoke_tool=AsyncMock(return_value={"success": 1}),
        )
        node = MagicMock(aclose=AsyncMock())
        node.agent_config = SimpleNamespace(_client_source="web")
        node.get_node_name.return_value = node_name
        node.tools = [original]
        node.tool_registry = ToolRegistry({tool_name: "filesystem_tools"})
        node.proxied_tool_names = set()
        action = ActionHistory(
            action_id="child-file-call",
            role=ActionRole.TOOL,
            action_type=tool_name,
            input={"function_name": tool_name, "arguments": {"path": "artifact.yml"}},
            status=ActionStatus.PROCESSING,
        )

        async def stream(_history):
            yield action

        node.execute_stream_with_interactions = stream
        with (
            patch.object(task_tool, "_create_node", return_value=node),
            patch.object(task_tool, "_build_node_input", return_value=Mock()),
        ):
            await task_tool.task(type=node_name, prompt="author a file")

        forwarded = bus._queue.get_nowait()
        event = action_to_sse_event(forwarded, 1, forwarded.action_id, proxied_tool_names={tool_name})
        client_executes = node_name == "gen_sql"
        assert event.data.payload.content[0].payload["proxied"] is client_executes
        assert (node.tools[0] is original) is (not client_executes)
        assert action.input == {"function_name": tool_name, "arguments": {"path": "artifact.yml"}}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("owner", [False, True])
    async def test_web_nested_forwarding_keeps_the_original_executor(self, task_tool, owner):
        from datus.api.services.action_sse_converter import action_to_sse_event
        from datus.schemas.action_bus import ActionBus

        action = ActionHistory(
            action_id="deep-file-call",
            role=ActionRole.TOOL,
            action_type="write_file",
            input={"function_name": "write_file", "arguments": {"path": "artifact.yml"}, "_proxied": owner},
            status=ActionStatus.PROCESSING,
        )
        for _ in range(3):
            bus = ActionBus()
            task_tool.set_action_bus(bus)
            node = MagicMock(aclose=AsyncMock())
            node.agent_config = SimpleNamespace(_client_source="web")
            node.proxied_tool_names = set() if owner else {"write_file"}

            async def stream(_history, child_action=action):
                yield child_action

            node.execute_stream_with_interactions = stream
            with (
                patch.object(task_tool, "_create_node", return_value=node),
                patch.object(task_tool, "_build_node_input", return_value=Mock()),
            ):
                await task_tool.task(type="gen_sql", prompt="forward nested activity")
            action = bus._queue.get_nowait()

        event = action_to_sse_event(action, 1, action.action_id, proxied_tool_names=set() if owner else {"write_file"})
        assert event.data.payload.content[0].payload["proxied"] is owner

    @pytest.mark.asyncio
    async def test_apply_proxy_tools_called_when_parent_has_patterns(self, task_tool):
        """When parent node has proxy_tool_patterns, apply_proxy_tools is called on the sub-agent node."""
        from datus.tools.proxy.tool_result_channel import ToolResultChannel

        parent_node = MagicMock()
        parent_node.proxy_tool_patterns = ["filesystem_tools.*"]
        parent_node.tool_channel = ToolResultChannel()
        task_tool.set_parent_node(parent_node)

        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.role = ActionRole.TOOL
        mock_action.output = {"sql": "SELECT 1", "response": "ok", "tokens_used": 10}

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                with patch("datus.tools.proxy.proxy_tool.apply_proxy_tools") as mock_apply:
                    result = await task_tool.task(type="gen_sql", prompt="test")

        mock_apply.assert_called_once_with(mock_node, parent_node.proxy_tool_patterns, channel=parent_node.tool_channel)
        assert result.success == 1

    @pytest.mark.asyncio
    async def test_apply_proxy_tools_not_called_when_parent_has_no_patterns(self, task_tool):
        """When parent node has no proxy_tool_patterns, apply_proxy_tools is NOT called."""
        parent_node = MagicMock()
        parent_node.proxy_tool_patterns = None
        task_tool.set_parent_node(parent_node)

        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.role = ActionRole.TOOL
        mock_action.output = {"sql": "SELECT 1", "response": "ok", "tokens_used": 10}

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                with patch("datus.tools.proxy.proxy_tool.apply_proxy_tools") as mock_apply:
                    result = await task_tool.task(type="gen_sql", prompt="test")

        mock_apply.assert_not_called()
        assert result.success == 1

    @pytest.mark.asyncio
    async def test_apply_proxy_tools_not_called_when_no_parent_node(self, task_tool):
        """When _parent_node is None, apply_proxy_tools is NOT called."""
        assert task_tool._parent_node is None

        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.role = ActionRole.TOOL
        mock_action.output = {"sql": "SELECT 1", "response": "ok", "tokens_used": 10}

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                with patch("datus.tools.proxy.proxy_tool.apply_proxy_tools") as mock_apply:
                    result = await task_tool.task(type="gen_sql", prompt="test")

        mock_apply.assert_not_called()
        assert result.success == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "subagent_type",
        ["semantic_modeling", "gen_sql_summary"],
    )
    async def test_fs_dependent_types_still_call_apply_proxy(self, task_tool, subagent_type):
        """FS-dependent subagents still call apply_proxy_tools (exclusion is internal to proxy_tool)."""
        from datus.tools.proxy.tool_result_channel import ToolResultChannel

        parent_node = MagicMock()
        parent_node.proxy_tool_patterns = ["*"]
        parent_node.tool_channel = ToolResultChannel()
        task_tool.set_parent_node(parent_node)

        mock_action = Mock(spec=ActionHistory)
        mock_action.status = ActionStatus.SUCCESS
        mock_action.role = ActionRole.ASSISTANT
        mock_action.output = {"response": "ok", "tokens_used": 10}

        mock_node = MagicMock(aclose=AsyncMock())

        async def mock_stream(ahm):
            yield mock_action

        mock_node.execute_stream_with_interactions = mock_stream

        with patch.object(task_tool, "_create_node", return_value=mock_node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                with patch("datus.tools.proxy.proxy_tool.apply_proxy_tools") as mock_apply:
                    result = await task_tool.task(type=subagent_type, prompt="test")

        mock_apply.assert_called_once_with(mock_node, parent_node.proxy_tool_patterns, channel=parent_node.tool_channel)
        assert result.success == 1


# ── session persistence + resume ───────────────────────────────────


def _build_persistent_mock_node(
    *,
    node_name: str = "gen_sql",
    session_id_to_assign: str = "gen_sql_session_abc12345",
    output: dict = None,
    status: ActionStatus = ActionStatus.SUCCESS,
    role: ActionRole = ActionRole.TOOL,
):
    """Construct a MagicMock that behaves like an AgenticNode for task-tool tests.

    The mock yields one action through ``execute_stream_with_interactions`` and
    exposes the AgenticNode surface that ``_execute_node`` touches:
    ``session_id``, ``session_subdir``, ``_session``, ``_session_manager``,
    ``session_manager.session_exists``, ``get_node_name``.
    """
    if output is None:
        output = {"sql": "SELECT 1", "response": "ok", "tokens_used": 10}

    mock_action = Mock(spec=ActionHistory)
    mock_action.status = status
    mock_action.role = role
    mock_action.output = output

    mock_node = MagicMock()
    mock_node.session_id = session_id_to_assign
    mock_node.session_subdir = None
    mock_node._session = None
    mock_node._session_manager = MagicMock()
    mock_node._session_manager.aclose_all_sessions = AsyncMock()
    mock_node.aclose = AsyncMock()
    mock_node.session_manager = mock_node._session_manager
    mock_node.session_manager.session_exists.return_value = True
    mock_node.get_node_name.return_value = node_name

    async def _mock_stream(ahm):
        yield mock_action

    mock_node.execute_stream_with_interactions = _mock_stream
    mock_node.execute_stream = _mock_stream
    return mock_node


@pytest.mark.ci
class TestNestedSessionLayout:
    """Real nodes: the subagent's .db must land under the main session, in the user's scope.

    ``AgenticNode.__init__`` caches its session manager while restoring state, so a
    ``session_subdir`` assigned after construction used to be ignored.
    """

    PARENT = "chat_session_parent01"
    USER = "alice"

    def _tool(self, real_agent_config):
        tool = SubAgentTaskTool(agent_config=real_agent_config)
        tool._parent_node = SimpleNamespace(session_id=self.PARENT, scope=self.USER)
        return tool

    def _nested_dir(self, real_agent_config) -> Path:
        return Path(real_agent_config.session_dir) / self.USER / self.PARENT

    @staticmethod
    def _seed(session_dir: str, session_id: str) -> None:
        session = SessionManager(session_dir=session_dir).get_session(session_id)
        asyncio.run(session.add_items([{"role": "user", "content": "earlier run"}]))

    def test_new_session_nests_under_parent_in_user_scope(self, real_agent_config, mock_llm_create):
        tool = self._tool(real_agent_config)
        node = tool._create_node("explore")

        tool._nest_session(node, self.PARENT)
        node.session_manager.create_session(node.session_id)

        assert Path(node.session_manager.session_dir) == self._nested_dir(real_agent_config)
        assert (self._nested_dir(real_agent_config) / f"{node.session_id}.db").is_file()
        assert not (Path(real_agent_config.session_dir) / f"{node.session_id}.db").exists()

    def test_resume_finds_nested_session(self, real_agent_config, mock_llm_create):
        sid = "explore_session_nested01"
        self._seed(str(self._nested_dir(real_agent_config)), sid)
        tool = self._tool(real_agent_config)
        node = tool._create_node("explore", session_id=sid)

        tool._nest_session(node, self.PARENT)

        assert Path(node.session_manager.session_dir) == self._nested_dir(real_agent_config)
        assert node.session_manager.session_exists(sid)

    def test_resume_does_not_reach_the_shared_flat_layout(self, real_agent_config, mock_llm_create):
        """The pre-fix flat dir is shared by every user; resume only looks in the user's own."""
        sid = "explore_session_legacy01"
        self._seed(real_agent_config.session_dir, sid)
        tool = self._tool(real_agent_config)
        node = tool._create_node("explore", session_id=sid)

        tool._nest_session(node, self.PARENT)

        assert Path(node.session_manager.session_dir) == self._nested_dir(real_agent_config)
        assert not node.session_manager.session_exists(sid)


class TestSessionPersistence:
    @pytest.mark.asyncio
    async def test_table_resume_accepts_unchanged_file_datasource(self, real_agent_config, mock_llm_create):
        from datus.schemas.database_context import EXECUTION_CONTEXT_META_KEY
        from tests.unit_tests.mock_llm_model import build_simple_response

        # Programmatic DbConfig instances can have a URI without a database.
        # The YAML loader would otherwise prefill the file stem.
        real_agent_config.current_db_config().database = ""
        tool = SubAgentTaskTool(real_agent_config, allowed_subagents=["gen_table"])
        sid = "gen_table_session_bound02"
        node = tool._create_node("gen_table", session_id=sid)
        try:
            session = node.session_manager.get_session(sid)
            await session.add_items([{"role": "user", "content": "Create a table."}])
            # Previous releases persisted no database when the SQLite config contained only a URI.
            saved = json.dumps({"datasource": real_agent_config.current_datasource})
            node.session_manager.save_session_meta(sid, EXECUTION_CONTEXT_META_KEY, saved)
            mock_llm_create.reset(responses=[build_simple_response("The table was created on the original target.")])
            with patch.object(tool, "_create_node", return_value=node):
                result = await tool.task(type="gen_table", session_id=sid, prompt="Summarize the previous task.")
            assert result.success == 1, result.error
            assert result.result["session_id"] == sid
        finally:
            await node.aclose()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("changed_coordinate", ["datasource", "database", "schema", None])
    async def test_table_resume_rejects_changed_or_unknown_target(
        self, real_agent_config, mock_llm_create, changed_coordinate
    ):
        from datus.schemas.database_context import EXECUTION_CONTEXT_META_KEY, execution_context_for_node

        tool = SubAgentTaskTool(real_agent_config, allowed_subagents=["gen_table"])
        sid = "gen_table_session_bound01"
        node = tool._create_node("gen_table", session_id=sid)
        session = node.session_manager.get_session(sid)
        history = [{"role": "user", "content": "Created the requested table on the original target."}]
        await session.add_items(history)
        original = execution_context_for_node(real_agent_config).to_dict(include_empty=True)
        if changed_coordinate:
            original[changed_coordinate] = f"original_{changed_coordinate}"
            node.session_manager.save_session_meta(sid, EXECUTION_CONTEXT_META_KEY, json.dumps(original))

        try:
            with patch.object(tool, "_create_node", return_value=node):
                result = await tool.task(type="gen_table", session_id=sid, prompt="Insert one row into the table.")

            assert result.success == 0
            assert result.result == {"blocker_code": "table_target_unverified", "session_id": sid, "type": "gen_table"}
            assert node._session_manager is None
            reopened = SessionManager(session_dir=real_agent_config.session_dir)
            try:
                assert await reopened.get_session(sid).get_items() == history
            finally:
                await reopened.aclose_all_sessions()
        finally:
            await node.aclose()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("subagent_type", ["gen_sql", "sales_analyst"])
    async def test_returns_session_id_in_result(self, task_tool, subagent_type):
        """A successful result identifies the resumable built-in or custom agent."""
        session_id = f"{subagent_type}_session_abc12345"
        node = _build_persistent_mock_node(session_id_to_assign=session_id)
        with patch.object(task_tool, "_create_node", return_value=node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type=subagent_type, prompt="show tables", description="explore schema")
        assert result.success == 1
        assert result.result["session_id"] == session_id
        assert result.result["type"] == subagent_type
        # Existing keys still intact
        assert result.result["sql"] == "SELECT 1"

    @pytest.mark.asyncio
    async def test_disk_path_includes_parent_session_id(self, task_tool):
        """When the parent has a session_id, node.session_subdir is set so the
        subagent .db nests under {sessions_dir}/{user_scope}/{parent_id}/."""
        parent = MagicMock()
        parent.session_id = "chat_session_parent01"
        parent.scope = "alice"
        parent.proxy_tool_patterns = None
        task_tool.set_parent_node(parent)

        node = _build_persistent_mock_node()
        with patch.object(task_tool, "_create_node", return_value=node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql", prompt="test")

        assert result.success == 1
        node.relocate_session.assert_called_once_with(scope="alice", session_subdir="chat_session_parent01")

    @pytest.mark.asyncio
    async def test_no_parent_session_falls_back_to_flat_path(self, task_tool):
        """Parent without a session_id falls back to a flat layout (no nesting)."""
        # task_tool fixture has no parent_node set by default.
        node = _build_persistent_mock_node()
        with patch.object(task_tool, "_create_node", return_value=node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql", prompt="test")
        assert result.success == 1
        # Without a parent session_id, session_subdir stays None.
        assert node.session_subdir is None
        # The returned session_id is still valid so the caller can resume later.
        assert result.result["session_id"] == "gen_sql_session_abc12345"

    @pytest.mark.asyncio
    async def test_resume_loads_prior_session(self, task_tool):
        """A valid session_id passes through and is set on the node before
        _get_or_create_session runs (so AgenticNode loads from disk)."""
        node = _build_persistent_mock_node(session_id_to_assign="gen_sql_session_resume01")
        with patch.object(task_tool, "_create_node", return_value=node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(
                    type="gen_sql",
                    prompt="refine: use INNER JOIN",
                    description="refinement",
                    session_id="gen_sql_session_resume01",
                )
        # session_exists was consulted on the node-owned manager
        node.session_manager.session_exists.assert_called_once_with("gen_sql_session_resume01")
        # The pre-existing id was assigned (caller-supplied wins over auto-gen)
        assert node.session_id == "gen_sql_session_resume01"
        assert result.success == 1
        assert result.result["session_id"] == "gen_sql_session_resume01"
        assert result.result["type"] == "gen_sql"

    @pytest.mark.asyncio
    async def test_resume_prefix_mismatch_returns_error(self, task_tool):
        """type='gen_sql' with a session_id from gen_visual_report must be rejected."""
        node = _build_persistent_mock_node()
        with patch.object(task_tool, "_create_node", return_value=node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(
                    type="gen_sql", prompt="x", session_id="gen_visual_report_session_xx123456"
                )
        assert result.success == 0
        assert "belongs to subagent type" in result.error
        assert "gen_visual_report" in result.error

    @pytest.mark.asyncio
    @pytest.mark.parametrize("blank", ["", "   "])
    async def test_blank_session_id_starts_a_new_session(self, task_tool, blank):
        """A model that sends session_id="" for a fresh run must not hit the resume path."""
        node = _build_persistent_mock_node(session_id_to_assign="gen_sql_session_new12345")
        with patch.object(task_tool, "_create_node", return_value=node) as create_node:
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql", prompt="x", session_id=blank)
        assert result.success == 1
        assert result.result["session_id"] == "gen_sql_session_new12345"
        assert create_node.call_args.kwargs.get("session_id") is None
        node.session_manager.session_exists.assert_not_called()

    @pytest.mark.asyncio
    async def test_resume_invalid_format_returns_error(self, task_tool):
        """Path-traversal / illegal characters fail the session_id format check."""
        result = await task_tool.task(type="gen_sql", prompt="x", session_id="../etc/passwd")
        assert result.success == 0
        assert "Invalid session_id format" in result.error

    @pytest.mark.asyncio
    async def test_resume_missing_file_returns_error(self, task_tool):
        """A well-formed, prefix-matching session_id whose .db is absent on disk
        is rejected with a clear 'not found' error rather than silently starting fresh."""
        node = _build_persistent_mock_node()
        node.session_manager.session_exists.return_value = False
        with patch.object(task_tool, "_create_node", return_value=node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql", prompt="x", session_id="gen_sql_session_missing1")
        assert result.success == 0
        assert "not found on disk" in result.error
        node.aclose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_failure_envelope_carries_session_id(self, task_tool):
        """Subagent failures still expose session_id under `result` so the parent
        can resume the partial subagent session (its .db is kept alive on disk)."""
        node = _build_persistent_mock_node(
            session_id_to_assign="gen_sql_session_failed01",
            output={"success": False, "error": "broken"},
            status=ActionStatus.FAILED,
        )
        with patch.object(task_tool, "_create_node", return_value=node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql", prompt="x")
        assert result.success == 0
        assert result.error  # subagent error surfaced
        assert result.result == {"session_id": "gen_sql_session_failed01", "type": "gen_sql"}

    @pytest.mark.asyncio
    async def test_stream_exception_returns_session_id(self, task_tool):
        """Mid-stream exceptions (e.g. MaxTurnsExceeded) must NOT propagate out
        of the task tool. They are converted into a failure envelope that still
        carries the subagent's session_id so the parent can resume the partial
        run with `task(session_id=..., prompt=...)`."""
        node = _build_persistent_mock_node(session_id_to_assign="gen_sql_session_maxturn1")

        async def _exploding_stream(_ahm):
            # Yield nothing — raise immediately, the way Runner propagates
            # MaxTurnsExceeded wrapped as DatusException upward.
            raise RuntimeError("Max turns exceeded: 30")
            yield  # pragma: no cover — make this a generator function

        node.execute_stream = _exploding_stream
        node.execute_stream_with_interactions = _exploding_stream

        with patch.object(task_tool, "_create_node", return_value=node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                result = await task_tool.task(type="gen_sql", prompt="long task")

        assert result.success == 0
        assert "Subagent stream failed" in result.error
        assert "Max turns exceeded" in result.error
        assert result.result == {
            "session_id": "gen_sql_session_maxturn1",
            "type": "gen_sql",
            "task_description": "gen_sql",
        }
        # Session handle release still ran in finally — partial .db survives on disk.
        node.aclose.assert_awaited_once()
        node._session_manager.delete_session.assert_not_called()

    @pytest.mark.asyncio
    async def test_node_creation_failure_omits_session_id(self, task_tool):
        """When the node never gets created (e.g. _create_node raises), there is
        no session_id to surface — the failure envelope's `result` stays None."""
        with patch.object(task_tool, "_create_node", side_effect=RuntimeError("init boom")):
            result = await task_tool.task(type="gen_sql", prompt="x")
        assert result.success == 0
        assert "Task execution failed" in result.error
        assert result.result is None

    @pytest.mark.asyncio
    async def test_finally_does_not_delete_session(self, task_tool):
        """The finally block must NOT call delete_session — the .db is kept
        alive for resume on later turns."""
        node = _build_persistent_mock_node()
        with patch.object(task_tool, "_create_node", return_value=node):
            with patch.object(task_tool, "_build_node_input", return_value=Mock()):
                await task_tool.task(type="gen_sql", prompt="test")
        # delete_session must never have been called on either the node or its manager.
        node.delete_session.assert_not_called()
        node._session_manager.delete_session.assert_not_called()
        # Releasing the in-memory handle IS expected, off the event loop.
        node.aclose.assert_awaited_once()
        node._session_manager.close_all_sessions.assert_not_called()

    @pytest.mark.asyncio
    async def test_schema_advertises_session_id_parameter(self, task_tool):
        """The LLM-facing schema must expose `session_id` (optional) so models
        learn they can resume a prior subagent conversation."""
        tools = task_tool.available_tools()
        schema = tools[0].params_json_schema
        assert "session_id" in schema["properties"]
        # Optional — must not be in required list.
        assert "session_id" not in schema.get("required", [])
        # Description guides the LLM to the iterative-refinement use case.
        desc = schema["properties"]["session_id"]["description"]
        assert "continue" in desc.lower()
        assert "type" in desc.lower()  # callout that types must match


@pytest.mark.ci
class TestSubagentInheritsParentDatabase:
    """A subagent spawned via the task tool must inherit the parent node's resolved
    physical database (and catalog/schema where supported).

    Regression guard: for a multi-database glob (``path_pattern``) datasource the default
    database is an arbitrary first-matched file, so a subagent that does NOT inherit the
    parent's database silently explores the wrong one — the root cause of a benchmark task
    delegating to ``explore`` and hanging on an unrelated bird database.
    """

    @staticmethod
    def _parent(database="", catalog="", db_schema="", connector_db=None):
        parent = MagicMock()
        parent.input.database = database
        parent.input.catalog = catalog
        parent.input.db_schema = db_schema
        if connector_db is None:
            parent.db_func_tool = None
        else:
            parent.db_func_tool.connector.database_name = connector_db
        return parent

    def test_parent_db_context_reads_parent_input(self, task_tool):
        task_tool._parent_node = self._parent(database="california_schools", catalog="cat", db_schema="sch")
        assert task_tool._parent_db_context() == {
            "database": "california_schools",
            "catalog": "cat",
            "db_schema": "sch",
        }

    def test_parent_db_context_falls_back_to_connector_database_name(self, task_tool):
        # Parent set no explicit database → use the connector's real database name, not the
        # datasource default (resolve_database_name_for_prompt contract).
        task_tool._parent_node = self._parent(database="", connector_db="california_schools")
        assert task_tool._parent_db_context()["database"] == "california_schools"

    def test_parent_db_context_ignores_mock_connector_database_name(self, task_tool):
        parent = MagicMock()
        parent.input.database = ""
        parent.input.catalog = None
        parent.input.db_schema = None
        task_tool._parent_node = parent

        assert task_tool._parent_db_context() == {
            "database": None,
            "catalog": None,
            "db_schema": None,
        }

    def test_parent_db_context_no_parent_returns_empty(self, task_tool):
        task_tool._parent_node = None
        assert task_tool._parent_db_context() == {}

    def test_apply_db_context_skips_fields_the_input_lacks(self):
        # ExploreNodeInput declares only `database`; catalog/db_schema must be skipped, not error.
        class OnlyDatabase:
            database = None

        obj = SubAgentTaskTool._apply_db_context(OnlyDatabase(), {"database": "db1", "catalog": "c", "db_schema": "s"})
        assert obj.database == "db1"
        assert not hasattr(obj, "catalog")

    def test_apply_db_context_sets_all_declared_fields(self):
        from datus.schemas.gen_sql_agentic_node_models import GenSQLNodeInput

        ctx = {"database": "california_schools", "catalog": "cat", "db_schema": "sch"}
        gen = SubAgentTaskTool._apply_db_context(GenSQLNodeInput(user_message="x"), ctx)
        assert (gen.database, gen.catalog, gen.db_schema) == ("california_schools", "cat", "sch")

    def test_build_node_input_explore_inherits_parent_database(self, real_agent_config, mock_llm_create):
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode
        from datus.schemas.explore_agentic_node_models import ExploreNodeInput

        tool = SubAgentTaskTool(agent_config=real_agent_config)
        tool._parent_node = self._parent(database="california_schools")
        node = ExploreAgenticNode(
            node_id="t",
            description="d",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        inp = tool._build_node_input(node, "explore schools")
        assert isinstance(inp, ExploreNodeInput)
        assert inp.database == "california_schools"

    def test_build_node_input_explore_no_parent_leaves_database_unset(self, real_agent_config, mock_llm_create):
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        tool = SubAgentTaskTool(agent_config=real_agent_config)
        tool._parent_node = None
        node = ExploreAgenticNode(
            node_id="t",
            description="d",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        inp = tool._build_node_input(node, "explore schools")
        assert inp.database is None

    def test_refresh_node_db_tools_rebuilds_when_database_inherited(self):
        node = MagicMock()
        node.input.database = "california_schools"
        node.db_func_tool = MagicMock()

        SubAgentTaskTool._refresh_node_db_tools(
            node,
            {"database": "california_schools", "catalog": None, "db_schema": None},
        )

        node.setup_tools.assert_called_once_with()

    def test_refresh_node_db_tools_preserves_ask_user_after_setup(self):
        read_query = Mock()
        read_query.name = "read_query"
        ask_user = Mock()
        ask_user.name = "ask_user"

        node = MagicMock()
        node.input.database = "california_schools"
        node.db_func_tool = MagicMock()
        node.tools = [read_query, ask_user]
        node.ask_user_tool.available_tools.return_value = [ask_user]

        def reset_tools():
            node.tools = [read_query]

        node.setup_tools.side_effect = reset_tools

        SubAgentTaskTool._refresh_node_db_tools(
            node,
            {"database": "california_schools", "catalog": None, "db_schema": None},
        )

        assert [tool.name for tool in node.tools] == ["read_query", "ask_user"]

    def test_refresh_node_db_tools_skips_when_database_absent(self):
        node = MagicMock()
        node.input.database = None
        node.db_func_tool = MagicMock()

        SubAgentTaskTool._refresh_node_db_tools(
            node,
            {"database": None, "catalog": None, "db_schema": None},
        )

        node.setup_tools.assert_not_called()


@pytest.mark.asyncio
async def test_task_delegation_reviews_plans_through_the_parent_session(task_tool, tmp_path):
    from datus.tools.proxy.semantic_plan_review import apply_semantic_plan_review
    from datus.tools.proxy.tool_result_channel import ToolResultChannel
    from tests.unit_tests.semantic_plan_support import plan_writer

    class ReadyChannel(ToolResultChannel):
        async def wait_for(self, call_id, timeout=None):
            waiting.set()
            return await super().wait_for(call_id, timeout)

    waiting = asyncio.Event()
    parent = SimpleNamespace(
        tools=[],
        semantic_plan_file_tool=None,
        tool_channel=ReadyChannel(),
        proxied_tool_names=set(),
        proxy_tool_patterns=[],
        session_id=None,
        scope="owner",
        pending_input_queue=None,
    )
    apply_semantic_plan_review(parent)
    task_tool.set_parent_node(parent)
    writer = plan_writer(tmp_path)
    child = MagicMock(aclose=AsyncMock())
    child.semantic_plan_file_tool = writer
    child.tools = writer.available_tools()
    child.proxied_tool_names = set()
    child.scope = "owner"
    child.session_id = "semantic_modeling_session_test"
    child.session_manager = None
    observed = []

    async def stream(*_args):
        observed.append(
            await child.tools[0].on_invoke_tool(
                SimpleNamespace(tool_call_id="nested-call"), json.dumps({"model_name": "sales", "plan_json": {}})
            )
        )
        return
        yield  # pragma: no cover

    child.execute_stream_with_interactions = stream
    with (
        patch.object(task_tool, "_create_node", return_value=child),
        patch.object(task_tool, "_refresh_node_db_tools"),
        patch.object(task_tool, "_build_node_input"),
    ):
        pending = asyncio.create_task(task_tool._execute_node("semantic_modeling", "plan sales"))
        try:
            await asyncio.wait_for(waiting.wait(), 2)
            preview = parent.tool_review_previews["nested-call"]
            child.action_bus.put.assert_called_once()
            assert child.action_bus.put.call_args.args[0].output["preview"] == preview
            assert not (tmp_path / preview["filePath"]).exists()
            assert "write_semantic_model_plan_file" in parent.proxied_tool_names
            assert "write_semantic_model_plan_file" in child.proxied_tool_names
            await parent.tool_channel.publish("nested-call", {"success": 1})
            await pending
            assert observed[0]["result"]["review_status"] == "accepted"
            assert (tmp_path / preview["filePath"]).read_text() == preview["newText"]
            assert not parent.tool_review_previews
        finally:
            parent.tool_channel.cancel_all()
            await pending


@pytest.mark.parametrize("outcome", ["generated", "skipped", "blocked"])
def test_semantic_result_keeps_host_validation_and_reconciliation(task_tool, outcome):
    """The parent receives structured host evidence for authored, reused and failed outcomes."""
    evidence = {
        "business_validation": {"status": "passed", "checks": ["native_month_of_year"]},
        "validation": {"status": "passed"},
        "reconciliation": {"success": True},
    }
    output = {
        "success": outcome != "blocked",
        "status": outcome,
        "semantic_models": ["subject/semantic_models/sales.yml"] if outcome == "generated" else [],
        "response": "Result",
        **evidence,
    }
    if outcome == "skipped":
        output["skip_reason"] = "no_semantic_change"
    result = task_tool._convert_to_func_result(output, session_id="semantic_session")
    assert bool(result.success) == (outcome != "blocked")
    for key, value in evidence.items():
        assert result.result[key] == value
    assert result.result["session_id"] == "semantic_session"


@pytest.mark.parametrize("kind", ["report", "dashboard"])
def test_visual_handoff_preserves_original_target_and_turn_across_retries(task_tool, tmp_path, kind):
    from types import SimpleNamespace

    original = f'Compare net revenue. <artifact-chart-card {kind}-slug="sales" chart-id="net" />'
    task_tool.agent_config.workspace_root = str(tmp_path)
    task_tool.set_parent_node(SimpleNamespace(input=SimpleNamespace(user_message=original)))
    node = task_tool._create_builtin_node(f"gen_visual_{kind}")
    first = task_tool._build_node_input(node, "Adjust the chart.", db_ctx={})
    retry = task_tool._build_node_input(node, "Retry the previous edit.", db_ctx={})
    assert getattr(retry, f"{kind}_slug") == "sales"
    assert retry.intent_timestamp == first.intent_timestamp
    assert retry.intent_message == original
    assert retry.user_message == "Retry the previous edit."


@pytest.mark.parametrize("kind", ["report", "dashboard"])
@pytest.mark.parametrize("target", ["request", "card", "repair"])
def test_explicit_parent_slug_falls_back_after_studio_context(task_tool, tmp_path, kind, target):
    from types import SimpleNamespace

    from datus.agent.node.chat_agentic_node import ChatAgenticNode
    from datus.agent.node.node_factory import create_node_input

    task_tool.agent_config.workspace_root = str(tmp_path)
    message = {
        "request": "Update the title",
        "card": f'Update <artifact-chart-card {kind}-slug="studio" />',
        "repair": f"Repair\n{kind} slug: studio",
    }[target]
    parent_input = create_node_input(message, MagicMock(spec=ChatAgenticNode), artifact_slug="requested")
    task_tool.set_parent_node(SimpleNamespace(input=parent_input))
    child = task_tool._create_builtin_node(f"gen_visual_{kind}")
    result = task_tool._build_node_input(child, "Update", db_ctx={})
    assert getattr(result, f"{kind}_slug") == ("requested" if target == "request" else "studio")


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_name", ["gen_sql", "gen_visual_report", "gen_table", "ask_metrics", "research"])
async def test_task_releases_owned_node_and_reopens_nested_history(
    real_agent_config, mock_llm_create, monkeypatch, agent_name
):
    from datus.tools.db_tools import db_manager
    from tests.unit_tests.mock_llm_model import MockLLMResponse

    config = real_agent_config
    config.agentic_nodes["ask_metrics"] = {"system_prompt": "ask_metrics", "tools": "db_tools.*"}
    config.agentic_nodes["research"] = {
        "node_class": "configurable",
        "description": "Research the supplied evidence.",
        "instructions": "Use supplied evidence.",
    }
    pool = db_manager.DBManager(config.datasource_configs)
    monkeypatch.setattr(db_manager, "_factory", lambda _: pool)
    tool = SubAgentTaskTool(config, allowed_subagents=[agent_name])
    tool._parent_node = SimpleNamespace(
        session_id="chat_session_parent01",
        scope="alice",
        proxy_tool_patterns=None,
        input=SimpleNamespace(database="california_schools") if agent_name in {"gen_sql", "ask_metrics"} else None,
    )
    nodes = []
    histories = []
    original_tools = []
    original_create = tool._create_node

    def create(*args, **kwargs):
        node = original_create(*args, **kwargs)
        nodes.append(node)
        assert (sum(pool._leases.values()) > 0) is (agent_name != "research")
        if agent_name != "research":
            original_tools.append(node.db_func_tool)
            node.execute_stream = run_child.__get__(node)
        return node

    async def run_child(node, *_):
        session = node._get_or_create_session()
        histories.append(await session.get_items())
        await session.add_items([{"role": "user", "content": "Prior nested prompt"}])
        yield ActionHistory.create_action(
            role=ActionRole.ASSISTANT,
            action_type="response",
            status=ActionStatus.SUCCESS,
            messages="Done",
            input_data={},
            output_data={"success": True, "response": "Done"},
        )

    monkeypatch.setattr(tool, "_create_node", create)
    mock_llm_create.reset(responses=[MockLLMResponse(content="Done")])
    try:
        result = await tool.task(type=agent_name, prompt="Inspect the available evidence.")
        assert result.success == 1, result.error
        assert sum(pool._leases.values()) == 0
        assert nodes[0]._session_manager is None
        sid = result.result["session_id"]
        nested_dir = Path(config.session_dir) / "alice" / "chat_session_parent01"
        assert (nested_dir / f"{sid}.db").is_file()

        results = [result]
        if agent_name == "gen_sql":
            results.append(await tool.task(type=agent_name, prompt="Continue.", session_id=sid))
        assert all(item.success == 1 for item in results), [item.error for item in results]
        assert {item.result["session_id"] for item in results} == {sid}
        expected_histories = {"gen_sql": [[], [{"role": "user", "content": "Prior nested prompt"}]], "research": []}
        assert histories == expected_histories.get(agent_name, [[]])
        assert sum(pool._leases.values()) == 0
    finally:
        for node in nodes:
            await node.aclose()
        for db_tool in original_tools:
            db_tool.close()
        pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_during_close", [False, True])
async def test_task_closes_stream_before_node_on_consumer_failure(task_tool, cancel_during_close):
    node = _build_persistent_mock_node()
    seen = []
    close_started = asyncio.Event()
    release_close = asyncio.Event()

    async def stream(_):
        try:
            yield ActionHistory.create_action(
                role=ActionRole.ASSISTANT, action_type="response", messages="Done", input_data={}
            )
        finally:
            close_started.set()
            await release_close.wait()
            seen.append("stream closed")

    async def close():
        seen.append("node closed")

    node.execute_stream_with_interactions = stream
    node.aclose = AsyncMock(side_effect=close)
    task_tool._action_bus = Mock()

    def fail_on_response(action):
        if action.action_type == "response":
            raise RuntimeError("Consumer failed")
        if action.action_type == SUBAGENT_COMPLETE_ACTION_TYPE:
            seen.append(action.status)

    task_tool._action_bus.put.side_effect = fail_on_response
    with patch.object(task_tool, "_create_node", return_value=node):
        runner = asyncio.create_task(task_tool.task(type="gen_sql", prompt="Inspect the database."))
        try:
            await asyncio.wait_for(close_started.wait(), timeout=3)
            if cancel_during_close:
                runner.cancel()
                release_close.set()
                with pytest.raises(asyncio.CancelledError):
                    await runner
            else:
                release_close.set()
                result = await runner
                assert result.success == 0
                assert "Consumer failed" in result.error
            assert seen == ["stream closed", ActionStatus.FAILED, "node closed"]
        finally:
            release_close.set()
            await asyncio.gather(runner, return_exceptions=True)


@pytest.mark.asyncio
async def test_chat_task_returns_saved_plan_without_model_changes(real_agent_config, mock_llm_create):
    from datus.agent.node.chat_agentic_node import ChatAgenticNode
    from datus.tools.permission.profiles import get_profile
    from tests.unit_tests.mock_llm_model import MockLLMResponse, MockToolCall
    from tests.unit_tests.tools.func_tool.test_semantic_plan_file_tools import SALES_YAML

    config = real_agent_config
    config.permissions_config = get_profile("dangerous")
    config.active_profile_name = "dangerous"
    model = config.path_manager.semantic_model_path(config.current_datasource) / "sales.yml"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text(SALES_YAML.replace("0.2.0.dev0", "0.3.0.dev0"))
    original = model.read_bytes(), model.stat().st_mtime_ns
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                content="",
                tool_calls=[
                    MockToolCall(
                        "write_semantic_model_plan_file",
                        {
                            "model_name": "sales",
                            "plan_json": {"summary": "Review the revenue definition"},
                            "semantic_model_file": str(model),
                        },
                    ),
                ],
            ),
        ]
    )
    chat = ChatAgenticNode("chat", "Chat", NodeType.TYPE_CHAT, agent_config=config)
    try:
        task = next(tool for tool in chat.tools if tool.name == "task")
        result = await task.on_invoke_tool(
            None,
            json.dumps({"type": "semantic_modeling", "prompt": "Save a plan only.", "description": "Plan sales"}),
        )
        written = next(
            call["output"] for call in mock_llm_create.tool_results if call["tool"] == "write_semantic_model_plan_file"
        )
        assert written["success"] == 1, written["error"]
        assert result["success"] == 1, result["error"]
        assert result["result"]["plan_path"] == written["result"]["path"]
        assert result["result"]["semantic_models"] == []
        saved = Path(config.project_root) / result["result"]["plan_path"]
        assert json.loads(saved.read_text())["plan"]["execution"] == "not_applied"
        assert (model.read_bytes(), model.stat().st_mtime_ns) == original
    finally:
        await chat.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("close_timeout", [False, True], ids=["drains", "times-out"])
async def test_visual_task_drains_finalizer_before_closing_database(
    real_agent_config, mock_llm_create, monkeypatch, close_timeout
):
    import threading

    from datus.tools.db_tools import db_manager
    from tests.unit_tests.mock_llm_model import MockLLMResponse

    config = real_agent_config
    pool = db_manager.DBManager(config.datasource_configs)
    monkeypatch.setattr(db_manager, "_factory", lambda _: pool)
    if close_timeout:
        monkeypatch.setattr("datus.agent.node.agentic_node._DATABASE_CLOSE_TIMEOUT", 0.05)
    mock_llm_create.reset(responses=[MockLLMResponse(content="Report ready")])
    tool = SubAgentTaskTool(config, allowed_subagents=["gen_visual_report"])
    create = tool._create_node
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finished = asyncio.Event()
    release = threading.Event()
    nodes = []
    descriptions = []

    def create_node(*args, **kwargs):
        node = create(*args, **kwargs)
        nodes.append(node)
        node._run_finalize = finalize.__get__(node)
        node._build_success_result = lambda ctx: build_result(node, ctx)
        return node

    def build_result(node, ctx):
        result = node.result_class(success=True, response="Report ready", tokens_used=0)
        node._active_artifact_slug = "test-report"
        ctx.extras["artifact_app_jsx_rel_path"] = "app.jsx"
        return result

    def finalize(node, slug, actions, progress, skip_narrative):
        loop.call_soon_threadsafe(started.set)
        try:
            assert release.wait(timeout=5)
            descriptions.append(node.db_func_tool.describe_table("schools"))
            return {}
        finally:
            loop.call_soon_threadsafe(finished.set)

    monkeypatch.setattr(tool, "_create_node", create_node)
    runner = asyncio.create_task(tool.task(type="gen_visual_report", prompt="Build a schools report."))
    waiter = asyncio.create_task(started.wait())
    try:
        await asyncio.wait({runner, waiter}, timeout=3, return_when=asyncio.FIRST_COMPLETED)
        assert started.is_set(), runner.result() if runner.done() else "Finalizer did not start"
        assert sum(pool._leases.values()) > 0
        for _ in range(2):
            runner.cancel()
            await asyncio.sleep(0)
        done, _ = await asyncio.wait({runner}, timeout=1 if close_timeout else 0.05)
        assert bool(done) is close_timeout
        if not close_timeout:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(runner), timeout=3)
        db_tool = nodes[0].db_func_tool
        assert db_tool._connection_lifetime.closed
        assert finished.is_set() is not close_timeout
        assert (sum(pool._leases.values()) > 0) is close_timeout
        release.set()
        _, close_job = nodes[0]._database_close_jobs[id(db_tool)]
        await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(close_job)), timeout=3)
        assert finished.is_set()
        assert descriptions[0].success == 1, descriptions[0].error
        assert sum(pool._leases.values()) == 0
    finally:
        release.set()
        waiter.cancel()
        await asyncio.gather(waiter, runner, return_exceptions=True)
        if started.is_set():
            await asyncio.wait_for(finished.wait(), timeout=3)
        for node in nodes:
            await node.aclose()
        pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("node_name", ["gen_sql", "ask_metrics", "chat", "explore"])
async def test_database_refresh_retires_previous_tools(real_agent_config, mock_llm_create, monkeypatch, node_name):
    import threading

    from datus.agent.node.chat_agentic_node import ChatAgenticNode
    from datus.tools.db_tools import db_manager

    config = real_agent_config
    config.agentic_nodes["gen_sql"]["tools"] = "db_tools.*,reference_template_tools.*"
    config.agentic_nodes["ask_metrics"] = {"system_prompt": "ask_metrics", "tools": "db_tools.*"}
    pool = db_manager.DBManager(config.datasource_configs)
    monkeypatch.setattr(db_manager, "_factory", lambda _: pool)
    if node_name == "chat":
        node = ChatAgenticNode(node_id="chat", description="Chat", node_type="chat", agent_config=config)
    else:
        node = SubAgentTaskTool(config)._create_node(node_name)
    original = node.db_func_tool
    close_original = original.close
    close_started = asyncio.Event()
    unblock_close = threading.Event()
    loop = asyncio.get_running_loop()
    closed = []
    intermediate = None
    switched_alias = None
    runner = None

    def close():
        closed.append(original)
        loop.call_soon_threadsafe(close_started.set)
        assert unblock_close.wait(timeout=5)
        close_original()

    monkeypatch.setattr(original, "close", close)
    try:
        assert sum(pool._leases.values()) == 1
        if node_name in {"gen_sql", "chat"}:
            node._update_database_connection("california_schools")
            intermediate = node.db_func_tool
            switched_alias = node.reference_template_tools.db_func_tool
        assert switched_alias is intermediate
        if node_name == "explore":
            node._setup_db_tools()
        else:
            node.setup_tools()
        template_tool = getattr(getattr(node, "reference_template_tools", None), "db_func_tool", None)
        assert template_tool is (node.db_func_tool if node_name in {"gen_sql", "chat"} else None)
        runner = asyncio.create_task(node.aclose())
        await asyncio.wait_for(close_started.wait(), timeout=2)
        done, _ = await asyncio.wait({runner}, timeout=0.05)
        assert not done
        unblock_close.set()
        await asyncio.wait_for(runner, timeout=3)
        assert closed == [original]
        assert sum(pool._leases.values()) == 0
    finally:
        unblock_close.set()
        if runner is not None:
            await asyncio.gather(runner, return_exceptions=True)
        close_original()
        if intermediate is not None:
            intermediate.close()
        await node.aclose()
        pool.close()


@pytest.mark.asyncio
async def test_node_closes_distinct_template_database_tool(real_agent_config, mock_llm_create):
    from datus.tools.func_tool.database import DBFuncTool

    config = real_agent_config
    config.agentic_nodes["gen_sql"]["tools"] = "db_tools.*,reference_template_tools.*"
    node = SubAgentTaskTool(config)._create_node("gen_sql")
    standalone = DBFuncTool(agent_config=config)
    node.reference_template_tools.db_func_tool = standalone
    pool = standalone._db_manager
    try:
        assert sum(pool._leases.values()) == 2
        await node.aclose()
        assert sum(pool._leases.values()) == 0
    finally:
        standalone.close()
        await node.aclose()
