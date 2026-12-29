# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Unit tests for ExploreAgenticNode.

Tests cover node initialization, tool setup (read-only tools only),
execute_stream flow, and integration with SubAgentTaskTool.

NO MOCK EXCEPT LLM: The only mock is LLMBaseModel.create_model -> MockLLMModel.
"""

from types import SimpleNamespace

import pytest

from datus.agent.node.agentic_node import AgenticNode
from datus.configuration.node_type import NodeType
from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus
from datus.schemas.explore_agentic_node_models import ExploreNodeInput
from tests.unit_tests.mock_llm_model import MockLLMModel, MockToolCall, build_simple_response, build_tool_then_response


class TestExploreAgenticNodeInit:
    """Tests for ExploreAgenticNode initialization."""

    def test_explore_inherits_from_agentic_node(self, real_agent_config, mock_llm_create):
        """ExploreAgenticNode should inherit from AgenticNode."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        node = ExploreAgenticNode(
            node_id="test_explore_1",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        assert isinstance(node, AgenticNode)

    def test_explore_is_not_gen_sql(self, real_agent_config, mock_llm_create):
        """ExploreAgenticNode should NOT be a GenSQLAgenticNode."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        node = ExploreAgenticNode(
            node_id="test_explore_2",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        assert not isinstance(node, GenSQLAgenticNode)

    def test_explore_node_name(self, real_agent_config, mock_llm_create):
        """Node name should be 'explore'."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        node = ExploreAgenticNode(
            node_id="test_explore_3",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        assert node.get_node_name() == "explore"

    def test_explore_default_max_turns(self, real_agent_config, mock_llm_create):
        """Omitting max_turns uses the default of 100."""
        real_agent_config.agentic_nodes["explore"].pop("max_turns")
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        node = ExploreAgenticNode(
            node_id="test_explore_4",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        assert node.max_turns == 100

    def test_explore_model_is_mock(self, real_agent_config, mock_llm_create):
        """Model should be the mock model."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        node = ExploreAgenticNode(
            node_id="test_explore_5",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        assert isinstance(node.model, MockLLMModel)


class TestExploreAgenticNodeTools:
    """Tests for ExploreAgenticNode tool setup (read-only enforcement)."""

    def test_explore_has_db_tools(self, real_agent_config, mock_llm_create):
        """After init, node should have database tools."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        node = ExploreAgenticNode(
            node_id="test_explore_tools_1",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        assert node.db_func_tool.agent_config is real_agent_config
        tool_names = [t.name for t in node.tools]
        assert "list_tables" in tool_names
        assert "describe_table" in tool_names
        assert "execute_sql" in tool_names

    def test_explore_db_tools_use_input_database(self, real_agent_config, mock_llm_create):
        """The initial DB tools use the physical database supplied when constructing the node."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode
        from datus.schemas.explore_agentic_node_models import ExploreNodeInput

        node = ExploreAgenticNode(
            node_id="test_explore_tools_database",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
            input_data=ExploreNodeInput(user_message="Explore schools", database="california_schools"),
        )

        assert node.db_func_tool._default_database == "california_schools"
        assert node.db_func_tool.read_only is True

    @pytest.mark.asyncio
    async def test_factory_explore_applies_turn_table_scope(self, real_agent_config, mock_llm_create):
        from datus.agent.node.node_factory import create_interactive_node, create_node_input
        from datus.tools.registry.contracts import tool_definition

        node = create_interactive_node("explore", real_agent_config, execution_mode="workflow")
        assert "list_tables" in {tool.name for tool in node.tools}
        node.input = create_node_input("Inspect SAT scores", node, scoped_tables=["satscores"])
        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[MockToolCall(name="describe_table", arguments={"table_name": "satscores"})],
                    content="Inspected SAT scores.",
                )
            ]
        )
        try:
            actions = [action async for action in node.execute_stream()]
            assert actions[-1].status == ActionStatus.SUCCESS
            db_names = {tool.name for tool in node.tools if tool_definition(tool).category == "db_tools"}
            assert db_names == {"describe_table", "execute_sql"}
            assert "list_tables" not in mock_llm_create.call_history[-1]["tools"]
            assert node.db_func_tool.describe_table("satscores").success == 1
            assert node.db_func_tool.describe_table("schools").success == 0
        finally:
            await node.aclose()

    def test_explore_has_readonly_filesystem_tools(self, real_agent_config, mock_llm_create):
        """Node should have read-only filesystem tools."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        node = ExploreAgenticNode(
            node_id="test_explore_tools_2",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        tool_names = [t.name for t in node.tools]
        # Read-only tools should be present
        assert "read_file" in tool_names
        assert "glob" in tool_names
        assert "grep" in tool_names

    def test_explore_excludes_write_tools(self, real_agent_config, mock_llm_create):
        """Node should NOT have write/edit/create/move filesystem tools."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        node = ExploreAgenticNode(
            node_id="test_explore_tools_3",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        tool_names = [t.name for t in node.tools]
        # Write tools should NOT be present
        assert "write_file" not in tool_names
        assert "edit_file" not in tool_names

    def test_explore_has_date_parsing_tools(self, real_agent_config, mock_llm_create):
        """Node should have date parsing tools."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        node = ExploreAgenticNode(
            node_id="test_explore_tools_4",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        tool_names = [t.name for t in node.tools]
        assert "parse_temporal_expressions" in tool_names

    def test_explore_has_no_mcp_servers(self, real_agent_config, mock_llm_create):
        """Node should have no MCP servers (lightweight)."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        node = ExploreAgenticNode(
            node_id="test_explore_tools_5",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        assert node.mcp_servers == {}

    def test_tool_registry_registers_categories(self, real_agent_config, mock_llm_create):
        """The tool registry must classify read-only tools into the right
        categories so ``db_tools.read_*`` ALLOW rules match under normal profile."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        node = ExploreAgenticNode(
            node_id="test_explore_tools_6",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        node._populate_tool_registry()
        registry = node.tool_registry.to_dict()
        assert registry.get("execute_sql") == "db_tools"
        assert registry.get("read_file") == "filesystem_tools"
        assert registry.get("parse_temporal_expressions") == "date_parsing_tools"

    def test_context_search_prompt_only_lists_available_tools(self, real_agent_config, mock_llm_create):
        """Explore prompt should not advertise context tools that are not exposed."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        node = ExploreAgenticNode(
            node_id="test_explore_tools_7",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        node.context_search_tools = SimpleNamespace(
            available_tools=lambda: [
                SimpleNamespace(name="list_subject_tree"),
                SimpleNamespace(name="search_reference_sql"),
                SimpleNamespace(name="get_reference_sql"),
            ]
        )

        prompt = node._get_system_prompt()

        assert "`list_subject_tree()`" in prompt
        assert "`search_reference_sql" in prompt
        assert "`get_reference_sql" in prompt
        assert "only when the required subject path is unknown" in prompt
        assert "does not require a taxonomy lookup" in prompt
        assert "Start with `list_subject_tree()`" not in prompt
        assert "call this first" not in prompt

    def test_output_format_limits_knowledge_and_file_lookups(self, real_agent_config, mock_llm_create):
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        node = ExploreAgenticNode(
            node_id="test_explore_output",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        output = node._get_system_prompt().partition("## Output Format")[2]
        assert "Return only the sections relevant to the assigned investigation" in output
        assert "For a knowledge-only or file-only lookup, report matching references" in output
        assert "or state that no matching evidence was found" in output
        assert "without probing unrelated database tables" in output


@pytest.mark.component
@pytest.mark.llm_harness
class TestExploreAgenticNodeExecution:
    """Tests for ExploreAgenticNode execute_stream."""

    @pytest.mark.asyncio
    async def test_explore_simple_response(self, real_agent_config, mock_llm_create):
        """execute_stream with simple text response produces USER and ASSISTANT actions."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        mock_llm_create.reset(
            responses=[
                build_simple_response("Found 3 tables: orders, customers, products."),
            ]
        )

        node = ExploreAgenticNode(
            node_id="test_explore_exec_1",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )

        node.input = ExploreNodeInput(
            user_message="Find tables related to orders",
            database="california_schools",
        )

        ahm = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(ahm):
            actions.append(action)

        # Should have at least USER + final ASSISTANT actions
        assert len(actions) >= 2
        # First action should be USER/PROCESSING
        assert actions[0].role == ActionRole.USER
        assert actions[0].status == ActionStatus.PROCESSING
        # Last action should be ASSISTANT/SUCCESS
        assert actions[-1].role == ActionRole.ASSISTANT
        assert actions[-1].status == ActionStatus.SUCCESS

    @pytest.mark.asyncio
    async def test_explore_with_tool_calls(self, real_agent_config, mock_llm_create):
        """execute_stream where LLM calls list_tables then responds."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[
                        MockToolCall(name="list_tables", arguments="{}"),
                    ],
                    content="Found tables: satscores, schools, frpm.",
                ),
            ]
        )

        node = ExploreAgenticNode(
            node_id="test_explore_exec_2",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )

        node.input = ExploreNodeInput(
            user_message="List all available tables",
            database="california_schools",
        )

        ahm = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(ahm):
            actions.append(action)

        roles = [a.role for a in actions]
        assert ActionRole.TOOL in roles
        assert ActionRole.USER in roles
        assert ActionRole.ASSISTANT in roles

        # Verify tool was actually called
        assert len(mock_llm_create.tool_results) >= 1
        tool_result = mock_llm_create.tool_results[0]
        assert tool_result["tool"] == "list_tables"
        assert tool_result["executed"] is True

    @pytest.mark.asyncio
    async def test_explore_result_has_response(self, real_agent_config, mock_llm_create):
        """Final result should contain the response text."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        mock_llm_create.reset(
            responses=[
                build_simple_response("Schema summary: table satscores has columns cds, AvgScrRead."),
            ]
        )

        node = ExploreAgenticNode(
            node_id="test_explore_exec_3",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )

        node.input = ExploreNodeInput(
            user_message="Describe satscores table",
            database="california_schools",
        )

        ahm = ActionHistoryManager()
        async for _ in node.execute_stream(ahm):
            pass

        assert node.result.success is True
        assert "satscores" in node.result.response

    @pytest.mark.asyncio
    async def test_explore_no_input_raises(self, real_agent_config, mock_llm_create):
        """execute_stream should raise DatusException if no input is set."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode
        from datus.utils.exceptions import DatusException

        node = ExploreAgenticNode(
            node_id="test_explore_exec_4",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )

        ahm = ActionHistoryManager()
        with pytest.raises(DatusException):
            async for _ in node.execute_stream(ahm):
                pass


@pytest.mark.acceptance
@pytest.mark.llm_harness
class TestExploreProductFlowAcceptance:
    """Deterministic coverage for read-only data exploration."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("database", ["california_schools", "unmatched_selector"])
    async def test_explore_lists_describes_and_samples_real_database(
        self, real_agent_config, mock_llm_create, database
    ):
        """Explore should traverse the real read-only DB tools without write access."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[
                        MockToolCall(name="list_tables", arguments={}),
                        MockToolCall(name="describe_table", arguments={"table_name": "satscores"}),
                        MockToolCall(
                            name="execute_sql",
                            arguments={"sql": "SELECT cds, AvgScrRead FROM satscores LIMIT 2"},
                        ),
                    ],
                    content="The satscores table includes school identifiers and SAT score columns.",
                ),
            ]
        )

        node = ExploreAgenticNode(
            node_id="test_explore_acceptance",
            description="Explore acceptance",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        node.input = ExploreNodeInput(
            user_message="Explore SAT score fields and provide a small sample.",
            database=database,
        )

        ahm = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(ahm):
            actions.append(action)

        executed_tools = {item["tool"] for item in mock_llm_create.tool_results if item["executed"]}
        assert {"list_tables", "describe_table", "execute_sql"} <= executed_tools
        assert "AvgScrRead" in str(mock_llm_create.tool_results)
        assert actions[-1].status == ActionStatus.SUCCESS
        assert node.result.success is True
        assert "satscores" in node.result.response

    @pytest.mark.asyncio
    async def test_factory_explore_applies_table_scope_to_prompt_and_calls(self, real_agent_config, mock_llm_create):
        from datus.agent.node.node_factory import create_interactive_node, create_node_input

        node = create_interactive_node("explore", real_agent_config, execution_mode="workflow")
        node.input = create_node_input(
            "Profile only the SAT scores table.",
            node,
            database="california_schools",
            scoped_tables=["satscores"],
        )
        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[
                        MockToolCall(name="describe_table", arguments={"table_name": "satscores"}),
                        MockToolCall(name="describe_table", arguments={"table_name": "schools"}),
                        MockToolCall(name="execute_sql", arguments={"sql": "SELECT COUNT(*) FROM schools"}),
                    ],
                    content="Profiled SAT scores.",
                )
            ]
        )

        ahm = ActionHistoryManager()
        actions = [action async for action in node.execute_stream(ahm)]

        request = mock_llm_create.call_history[0]
        assert {"describe_table", "execute_sql"} <= set(request["tools"])
        assert "list_tables" not in request["tools"]
        assert "Scoped tables: satscores" in request["instruction"]
        assert "AvgScrRead" in str(mock_llm_create.tool_results[0]["output"])
        assert "outside the scoped context" in str(mock_llm_create.tool_results[1]["output"])
        assert "Query references tables outside scoped context: schools" in str(
            mock_llm_create.tool_results[2]["output"]
        )
        assert actions[-1].status == ActionStatus.SUCCESS

        node.input = create_node_input(
            "Now profile schools.",
            node,
            database="california_schools",
            scoped_tables=["schools"],
        )
        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[MockToolCall(name="describe_table", arguments={"table_name": "schools"})],
                    content="Profiled schools.",
                )
            ]
        )
        actions = [action async for action in node.execute_stream(ahm)]

        assert "Scoped tables: schools" in mock_llm_create.call_history[0]["instruction"]
        assert mock_llm_create.tool_results[0]["output"]["success"] == 1
        assert actions[-1].status == ActionStatus.SUCCESS

    @pytest.mark.asyncio
    @pytest.mark.parametrize("grouped", [False, True], ids=["flat_scope", "datasource_scope"])
    async def test_factory_explore_keeps_configured_scope_when_narrowing(
        self, real_agent_config, mock_llm_create, grouped
    ):
        from datus.agent.node.node_factory import create_interactive_node, create_node_input

        configured = "satscores,schools"
        scope = (
            {"tables_by_datasource": {real_agent_config.current_datasource: configured}}
            if grouped
            else {"tables": configured}
        )
        real_agent_config.agentic_nodes["explore"] = {"scoped_context": scope}
        node = create_interactive_node("explore", real_agent_config, execution_mode="workflow")
        node.input = create_node_input("Profile these tables.", node, scoped_tables=["satscores", "frpm"])
        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[
                        MockToolCall(name="describe_table", arguments={"table_name": "satscores"}),
                        MockToolCall(name="describe_table", arguments={"table_name": "frpm"}),
                        MockToolCall(name="execute_sql", arguments={"sql": "SELECT COUNT(*) FROM schools"}),
                    ],
                    content="Profiled the permitted SAT scores table.",
                )
            ]
        )

        actions = [action async for action in node.execute_stream(ActionHistoryManager())]

        common, only_requested, only_configured = [result["output"] for result in mock_llm_create.tool_results]
        assert common["success"] == 1
        assert only_requested["error"] == "Table 'frpm' is outside the scoped context."
        assert only_configured["error"] == "Query references tables outside scoped context: schools"
        assert actions[-1].status == ActionStatus.SUCCESS

    @pytest.mark.asyncio
    async def test_factory_explore_recovers_same_scope_after_connection_failure(
        self, real_agent_config, mock_llm_create, monkeypatch
    ):
        from datus.agent.node.node_factory import create_interactive_node, create_node_input
        from datus.tools.func_tool import DBFuncTool

        node = create_interactive_node("explore", real_agent_config, execution_mode="workflow")
        node.input = create_node_input("Inspect SAT scores.", node, scoped_tables=["satscores"])
        mock_llm_create.reset(
            responses=[
                build_simple_response("Database unavailable."),
                build_tool_then_response(
                    tool_calls=[MockToolCall(name="describe_table", arguments={"table_name": "satscores"})],
                    content="Profiled SAT scores.",
                ),
            ]
        )

        def connection_unavailable(*args, **kwargs):
            raise OSError("database file is busy")

        history = ActionHistoryManager()
        with monkeypatch.context() as patch:
            patch.setattr(DBFuncTool, "_resolve_connector", connection_unavailable)
            first_turn = [action async for action in node.execute_stream(history)]

        assert first_turn[-1].status == ActionStatus.SUCCESS
        assert {"list_tables", "describe_table", "execute_sql"}.isdisjoint(mock_llm_create.call_history[0]["tools"])

        second_turn = [action async for action in node.execute_stream(history)]

        assert second_turn[-1].status == ActionStatus.SUCCESS
        assert mock_llm_create.tool_results[0]["output"]["success"] == 1
        assert "AvgScrRead" in str(mock_llm_create.tool_results[0]["output"])
        assert "list_tables" not in mock_llm_create.call_history[1]["tools"]


class TestExploreNodeTypeRegistration:
    """Tests for ExploreAgenticNode type registration."""

    def test_type_explore_exists(self):
        """TYPE_EXPLORE should be defined in NodeType."""
        assert hasattr(NodeType, "TYPE_EXPLORE")
        assert NodeType.TYPE_EXPLORE == "explore"

    def test_type_explore_in_action_types(self):
        """TYPE_EXPLORE should be in ACTION_TYPES list."""
        assert NodeType.TYPE_EXPLORE in NodeType.ACTION_TYPES

    def test_type_explore_has_description(self):
        """TYPE_EXPLORE should have a description."""
        desc = NodeType.get_description(NodeType.TYPE_EXPLORE)
        assert desc == "Read-only data exploration and context gathering"

    def test_type_input_explore(self):
        """NodeType.type_input should handle explore type."""
        inp = NodeType.type_input(
            NodeType.TYPE_EXPLORE,
            {"user_message": "test explore"},
        )
        assert isinstance(inp, ExploreNodeInput)
        assert inp.user_message == "test explore"

    def test_node_factory_creates_explore(self, real_agent_config, mock_llm_create):
        """Node.new_instance should create ExploreAgenticNode for TYPE_EXPLORE."""
        from datus.agent.node.explore_agentic_node import ExploreAgenticNode
        from datus.agent.node.node import Node

        node = Node.new_instance(
            node_id="factory_test",
            description="Factory test",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )
        assert isinstance(node, ExploreAgenticNode)


class TestExploreUpdateContext:
    """Tests for ExploreAgenticNode update_context (should be no-op)."""

    def test_update_context_is_noop(self, real_agent_config, mock_llm_create):
        """update_context should return success but not modify workflow."""
        from unittest.mock import MagicMock

        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        node = ExploreAgenticNode(
            node_id="test_explore_ctx",
            description="Test Explore node",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )

        mock_workflow = MagicMock()
        result = node.update_context(mock_workflow)
        assert result["success"] is True
        assert "read-only" in result["message"]


class TestExploreSystemPromptCurrentDate:
    """Verify current_date is injected into the system prompt."""

    def test_system_prompt_contains_current_date(self, real_agent_config, mock_llm_create):
        from unittest.mock import patch

        from datus.agent.node.explore_agentic_node import ExploreAgenticNode

        node = ExploreAgenticNode(
            node_id="test_explore_date",
            description="Test current_date",
            node_type=NodeType.TYPE_EXPLORE,
            agent_config=real_agent_config,
            node_name="explore",
        )

        with patch(
            "datus.utils.time_utils.get_default_current_date",
            return_value="2025-06-15",
        ):
            prompt = node._get_system_prompt()
        assert "2025-06-15" in prompt
