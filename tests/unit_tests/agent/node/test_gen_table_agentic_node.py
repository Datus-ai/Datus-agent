# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Unit tests for GenTableAgenticNode.

Tests cover:
- Node creation in workflow and interactive modes
- Tools setup (DBFuncTool + execute_ddl)
- Max turns configuration
- Streaming execution with MockLLMModel
- Input validation

Design principle: NO mock except LLM.
- Real AgentConfig (from conftest `real_agent_config`)
- Real SQLite database (california_schools.sqlite)
- Real Tools (DBFuncTool)
- Real PromptManager (using built-in templates)
- The ONLY mock: LLMBaseModel.create_model -> MockLLMModel (via `mock_llm_create`)
"""

import json
from copy import copy

import pytest

from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus
from datus.schemas.semantic_agentic_node_models import SemanticNodeInput
from tests.unit_tests.mock_llm_model import MockToolCall, build_simple_response, build_tool_then_response

# ---------------------------------------------------------------------------
# Initialization Tests
# ---------------------------------------------------------------------------


class TestGenTableAgenticNodeInit:
    """Tests for GenTableAgenticNode initialization."""

    def test_node_name(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        assert node.NODE_NAME == "gen_table"
        assert node.get_node_name() == "gen_table"

    @pytest.mark.asyncio
    async def test_continuation_keeps_matching_target(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode
        from datus.schemas.database_context import EXECUTION_CONTEXT_META_KEY, execution_context_for_node

        real_agent_config.services.datasources["other"] = copy(real_agent_config.current_db_config())
        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        node.input = SemanticNodeInput(user_message="Continue the delivered table")
        session = node.session_manager.get_session(node.session_id)
        await session.add_items([{"role": "user", "content": "Create the requested table"}])
        target = execution_context_for_node(real_agent_config, node.input)
        node.session_manager.save_session_meta(node.session_id, EXECUTION_CONTEXT_META_KEY, target.identity)

        assert node.continuation_target_error() is None
        node.input.datasource = "other"
        error = node.continuation_target_error()
        assert error and '"datasource":"other"' in error and "No continuation was executed" in error

    def test_inherits_agentic_node(self, real_agent_config, mock_llm_create):
        from datus.agent.node.agentic_node import AgenticNode
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        assert isinstance(node, AgenticNode)

    def test_node_id(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        assert node.id == "gen_table_node"

    def test_setup_tools_includes_execute_sql(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        tool_names = [tool.name for tool in node.tools]
        # Unified SQL tool (covers CREATE TABLE / CTAS); legacy split tools are internal.
        assert "execute_sql" in tool_names
        # None of the legacy split tools may leak onto the LLM surface.
        for legacy in ("execute_ddl", "read_query", "execute_write"):
            assert legacy not in tool_names, f"legacy SQL tool {legacy!r} should not be exposed"

    def test_setup_tools_includes_standard_db_tools(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        tool_names = [tool.name for tool in node.tools]
        assert "list_tables" in tool_names
        assert "describe_table" in tool_names
        assert "execute_sql" in tool_names

    def test_setup_tools_includes_filesystem_tools(self, real_agent_config, mock_llm_create):
        """gen_table node should include filesystem tools for SQL artifact handling."""
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        tool_names = [tool.name for tool in node.tools]
        assert "read_file" in tool_names
        assert "write_file" in tool_names
        assert "check_semantic_object_exists" not in tool_names

    def test_max_turns_from_config(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        # real_agent_config has gen_table.max_turns = 10
        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        assert node.max_turns == 10

    def test_max_turns_default(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        original = real_agent_config.agentic_nodes.pop("gen_table", None)
        try:
            node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
            assert node.max_turns == 100
        finally:
            if original is not None:
                real_agent_config.agentic_nodes["gen_table"] = original

    def test_workflow_mode_has_no_hooks(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        assert node.execution_mode == "workflow"

    def test_tool_registry_buckets_db_and_filesystem(self, real_agent_config, mock_llm_create):
        """DB helpers (incl. ``execute_sql``) land in ``db_tools`` and FS tools
        in ``filesystem_tools`` so profile rules gate them correctly."""
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        node._populate_tool_registry()
        registry = node.tool_registry.to_dict()
        assert registry.get("execute_sql") == "db_tools"
        assert registry.get("write_file") == "filesystem_tools"

    def test_interactive_mode(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="interactive")
        assert node.execution_mode == "interactive"

    def test_db_func_tool_initialized(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        assert node.db_func_tool.agent_config is real_agent_config


# ---------------------------------------------------------------------------
# Execution Tests
# ---------------------------------------------------------------------------


@pytest.mark.component
@pytest.mark.llm_harness
class TestGenTableAgenticNodeExecution:
    """Tests for GenTableAgenticNode streaming execution."""

    @pytest.mark.asyncio
    async def test_simple_response(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        mock_llm_create.reset(
            responses=[
                build_simple_response("Table creation completed."),
            ]
        )

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        node.input = SemanticNodeInput(user_message="Create a wide table from orders and customers")

        action_manager = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(action_manager):
            actions.append(action)

        assert len(actions) >= 2
        assert actions[0].role == ActionRole.USER
        assert actions[0].status == ActionStatus.PROCESSING
        assert actions[-1].status == ActionStatus.SUCCESS

    @pytest.mark.asyncio
    async def test_with_db_tool_calls(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[
                        MockToolCall(
                            name="describe_table",
                            arguments=json.dumps({"table_name": "satscores"}),
                        ),
                    ],
                    content="I have examined the satscores table and proposed the wide table.",
                ),
            ]
        )

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        node.input = SemanticNodeInput(user_message="Create wide table from satscores")

        action_manager = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(action_manager):
            actions.append(action)

        assert len(actions) >= 4
        tool_actions = [a for a in actions if a.role == ActionRole.TOOL]
        assert len(tool_actions) >= 2

        tool_results = mock_llm_create.tool_results
        assert len(tool_results) >= 1
        assert tool_results[0]["tool"] == "describe_table"
        assert tool_results[0]["executed"] is True

    @pytest.mark.asyncio
    async def test_input_not_set_raises(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        node.input = None

        action_manager = ActionHistoryManager()
        from datus.utils.exceptions import DatusException

        with pytest.raises(DatusException):
            async for _ in node.execute_stream(action_manager):
                pass

    @pytest.mark.asyncio
    async def test_execution_interrupted_propagates(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode
        from datus.cli.execution_state import ExecutionInterrupted

        async def _raise_interrupted(*args, **kwargs):
            raise ExecutionInterrupted("User pressed ESC")
            yield  # noqa: makes this an async generator

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        node.input = SemanticNodeInput(user_message="Create table")
        mock_llm_create.generate_with_tools_stream = _raise_interrupted

        action_manager = ActionHistoryManager()
        with pytest.raises(ExecutionInterrupted):
            async for _ in node.execute_stream(action_manager):
                pass

    @pytest.mark.asyncio
    async def test_execution_error_yields_error_action(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        async def _raise_error(*args, **kwargs):
            raise RuntimeError("LLM error")
            yield  # noqa

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        node.input = SemanticNodeInput(user_message="Create table")
        mock_llm_create.generate_with_tools_stream = _raise_error

        action_manager = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(action_manager):
            actions.append(action)

        assert len(actions) >= 2
        last = actions[-1]
        assert last.status == ActionStatus.FAILED
        assert last.action_type == "error"

    @pytest.mark.asyncio
    async def test_with_database_context(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        mock_llm_create.reset(
            responses=[
                build_simple_response("Table created with database context."),
            ]
        )

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        node.input = SemanticNodeInput(
            user_message="Create wide table",
            database="california_schools",
        )

        action_manager = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(action_manager):
            actions.append(action)

        assert len(actions) >= 2
        assert actions[-1].status == ActionStatus.SUCCESS

        assert len(mock_llm_create.call_history) >= 1
        call = mock_llm_create.call_history[0]
        prompt = call.get("prompt", "")
        assert "california_schools" in prompt


@pytest.mark.acceptance
@pytest.mark.llm_harness
class TestGenTableWritePathAcceptance:
    """Deterministic product-flow coverage for the gen_table DDL path."""

    @pytest.mark.asyncio
    async def test_gen_table_executes_ctas_and_result_is_queryable(self, mutable_real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        ctas_sql = "CREATE TABLE school_count_summary AS SELECT COUNT(*) AS school_count FROM schools"
        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[
                        MockToolCall("execute_sql", {"sql": ctas_sql}),
                    ],
                    content="Created school_count_summary.",
                )
            ]
        )

        node = GenTableAgenticNode(agent_config=mutable_real_agent_config, execution_mode="workflow")
        node.input = SemanticNodeInput(user_message="Create a table with the total number of schools.")

        action_manager = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(action_manager):
            actions.append(action)

        tool_results = [item for item in mock_llm_create.tool_results if item["tool"] == "execute_sql"]
        assert len(tool_results) == 1
        assert tool_results[0]["executed"] is True
        assert "school_count_summary" in str(tool_results[0]["output"])

        query_result = node.db_func_tool.read_query("SELECT school_count FROM school_count_summary")
        assert query_result.success == 1
        assert "school_count" in str(query_result.result)
        assert actions[-1].status == ActionStatus.SUCCESS
        assert "school_count_summary" in str(actions[-1].output)


# ---------------------------------------------------------------------------
# Template Context Tests
# ---------------------------------------------------------------------------


class TestPrepareTemplateContextGenTable:
    def test_template_context_contains_required_keys(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        user_input = SemanticNodeInput(user_message="Create table")
        context = node._prepare_template_context(user_input)

        assert "native_tools" in context
        assert "mcp_tools" in context
        assert "has_ask_user_tool" in context

    @pytest.mark.asyncio
    async def test_native_tools_match_post_permission_stream_tools(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode
        from datus.tools.permission.permission_config import PermissionConfig, PermissionRule

        real_agent_config.restrict_tool_visibility = True
        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        assert "list_tables" in {tool.name for tool in node.tools}
        node.permission_manager.switch_profile(
            "dangerous",
            user_overrides=PermissionConfig(
                rules=[PermissionRule(tool="db_tools", pattern="list_tables", permission="deny")]
            ),
        )
        node.input = SemanticNodeInput(user_message="Review the table request")
        mock_llm_create.reset(responses=[build_simple_response("Reviewed.")])
        try:
            _ = [action async for action in node.execute_stream()]
            call = mock_llm_create.call_history[-1]
            advertised = next(line for line in call["instruction"].splitlines() if line.startswith("- Native tools: "))
            assert "list_tables" not in call["tools"]
            assert "bash" in call["tools"]
            assert advertised.removeprefix("- Native tools: ").split(", ") == call["tools"]
            assert call["tools"] == [tool.name for tool in node.tools]
        finally:
            await node.aclose()

    def test_template_context_shows_execute_sql_tool(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        user_input = SemanticNodeInput(user_message="Create table")
        context = node._prepare_template_context(user_input)

        assert "execute_sql" in context["native_tools"]

    def test_workflow_prompt_uses_non_interactive_authorization(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        context = node._prepare_template_context(SemanticNodeInput(user_message="Create table"))
        prompt = node._get_system_prompt(context)

        assert "Workflow Mode Has No ask_user" in prompt
        assert "Call `ask_user` with the COMPLETE DDL SQL" not in prompt
        assert "Proceed only for explicit non-destructive CREATE TABLE / CTAS requests" in prompt
        assert "For new tables, treat the request as authorization only" in prompt
        assert "For a follow-up to a table this session already delivered" in prompt
        assert "or an existing table received through a verified recovery handoff" in prompt
        assert "normal write-permission policy" in prompt

    def test_interactive_prompt_keeps_ddl_confirmation(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode

        node = GenTableAgenticNode(agent_config=real_agent_config, execution_mode="interactive")
        context = node._prepare_template_context(SemanticNodeInput(user_message="Create table"))
        prompt = node._get_system_prompt(context)

        assert "DDL Must Be Inside ask_user" in prompt
        assert "verified recovery handoff for an existing table" in prompt
        assert "Call `ask_user` with the COMPLETE DDL SQL" in prompt


# ---------------------------------------------------------------------------
# NodeType and Node Factory Tests
# ---------------------------------------------------------------------------


class TestGenTableNodeType:
    """Tests for NodeType integration with gen_table."""

    def test_type_input_gen_table(self):
        """NodeType.type_input should handle TYPE_GEN_TABLE and return SemanticNodeInput."""
        from datus.configuration.node_type import NodeType

        inp = NodeType.type_input(
            NodeType.TYPE_GEN_TABLE,
            {"user_message": "create wide table"},
        )
        assert isinstance(inp, SemanticNodeInput)
        assert inp.user_message == "create wide table"

    def test_node_factory_creates_gen_table(self, real_agent_config, mock_llm_create):
        """Node.new_instance should create GenTableAgenticNode for TYPE_GEN_TABLE."""
        from datus.agent.node import Node
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode
        from datus.configuration.node_type import NodeType

        node = Node.new_instance(
            node_id="test_gen_table",
            description="Test gen_table factory",
            node_type=NodeType.TYPE_GEN_TABLE,
            input_data=None,
            agent_config=real_agent_config,
            tools=[],
        )
        assert isinstance(node, GenTableAgenticNode)
        assert node.execution_mode == "workflow"

    def test_node_factory_with_input_data(self, real_agent_config, mock_llm_create):
        """Node.new_instance should set input when input_data is provided."""
        from datus.agent.node import Node
        from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode
        from datus.configuration.node_type import NodeType

        input_data = SemanticNodeInput(user_message="test input")
        node = Node.new_instance(
            node_id="test_gen_table",
            description="Test gen_table factory",
            node_type=NodeType.TYPE_GEN_TABLE,
            input_data=input_data,
            agent_config=real_agent_config,
            tools=[],
        )
        assert isinstance(node, GenTableAgenticNode)
        assert node.input.user_message == "test input"
