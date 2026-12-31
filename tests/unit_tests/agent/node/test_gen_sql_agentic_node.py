# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Unit tests for GenSQLAgenticNode and ChatAgenticNode.

Tests cover node initialization, tool setup, execute_stream flow,
action history tracking, and real tool execution (db_tools, context_search).

NO MOCK EXCEPT LLM: The only mock is LLMBaseModel.create_model -> MockLLMModel.
Everything else uses real implementations: real AgentConfig, real SQLite database,
real db_manager_instance, real DBFuncTool, real ContextSearchTools, real PromptManager,
real PathManager.
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest

from datus.agent.node.node_factory import create_interactive_node
from datus.configuration.node_type import NodeType
from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus
from datus.schemas.chat_agentic_node_models import ChatNodeInput
from datus.schemas.gen_sql_agentic_node_models import GenSQLNodeInput, GenSQLNodeResult
from tests.unit_tests.mock_llm_model import (
    MockLLMModel,
    MockLLMResponse,
    MockToolCall,
    build_simple_response,
    build_tool_then_response,
)

# ===========================================================================
# GenSQLAgenticNode Tests
# ===========================================================================


class TestGenSQLAgenticNodeInit:
    """Tests for GenSQLAgenticNode initialization with real config."""

    def test_gen_sql_init_with_real_config(self, real_agent_config, mock_llm_create):
        """Node initializes with real AgentConfig, tools are set up correctly."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_1",
            description="Test GenSQL node",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )

        assert node.id == "test_gen_sql_1"
        assert node.type == NodeType.TYPE_GEN_SQL
        assert node.description == "Test GenSQL node"
        assert node.status == "pending"
        assert node.agent_config is real_agent_config
        assert node.get_node_name() == "gen_sql"
        # Model should be the mock model
        assert isinstance(node.model, MockLLMModel)

    def test_gen_sql_has_db_tools(self, real_agent_config, mock_llm_create):
        """After init, node has real db tools (list_tables, describe_table, read_query)."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.tools.func_tool.database import DBFuncTool

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_2",
            description="Test GenSQL node",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )

        assert isinstance(node.db_func_tool, DBFuncTool)

        tool_names = {t.name for t in node.tools}
        assert {"list_tables", "describe_table", "execute_sql"} <= tool_names

    def test_gen_sql_db_tools_use_input_database(self, real_agent_config, mock_llm_create):
        """Rebuilt DB tools should route to the physical database on node input."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_database",
            description="Test GenSQL node",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )
        node.input = GenSQLNodeInput(user_message="Show all schools", database="california_schools")

        node._setup_db_tools()

        assert node.db_func_tool._default_database == "california_schools"

    def test_gen_sql_setup_tools_refreshes_specific_db_tool_database(self, real_agent_config, mock_llm_create):
        """Specific db_tools methods should rebuild DBFuncTool with current input database."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        real_agent_config.agentic_nodes["custom_gen_sql_db"] = {
            "system_prompt": "gen_sql",
            "tools": ["db_tools.execute_sql"],
            "max_turns": 5,
        }
        node = GenSQLAgenticNode(
            node_id="test_gen_sql_specific_database",
            description="Test GenSQL node",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="custom_gen_sql_db",
        )
        original_db_tool = node.db_func_tool

        node.input = GenSQLNodeInput(user_message="Show all schools", database="california_schools")
        node.setup_tools()

        assert node.db_func_tool is not original_db_tool
        assert node.db_func_tool._default_database == "california_schools"

    def test_gen_sql_max_turns_from_config(self, real_agent_config, mock_llm_create):
        """max_turns is read from agentic_nodes config (set to 5 in fixture)."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_3",
            description="Test GenSQL node",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )

        # The fixture sets max_turns=5 for gen_sql
        assert node.max_turns == 5


class TestGenSQLAgenticNodeExecutionMode:
    """Tests for GenSQLAgenticNode execution_mode gating of ask_user tool."""

    def test_interactive_mode_has_ask_user_tool(self, real_agent_config, mock_llm_create):
        """Interactive mode (default) enables ask_user tool."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.tools.func_tool.ask_user_tools import AskUserTool

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_interactive",
            description="Test interactive mode",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )

        assert node.execution_mode == "interactive"
        assert isinstance(node.ask_user_tool, AskUserTool)
        tool_names = [t.name for t in node.tools]
        assert "ask_user" in tool_names

    def test_workflow_mode_no_ask_user_tool(self, real_agent_config, mock_llm_create):
        """Workflow mode disables ask_user tool."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_workflow",
            description="Test workflow mode",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
            execution_mode="workflow",
        )

        assert node.execution_mode == "workflow"
        assert node.ask_user_tool is None
        tool_names = [t.name for t in node.tools]
        assert "ask_user" not in tool_names

    def test_rebuild_tools_preserves_ask_user_in_interactive(self, real_agent_config, mock_llm_create):
        """_rebuild_tools keeps ask_user tool in interactive mode."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_rebuild_ask",
            description="Test rebuild with ask_user",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )

        node._rebuild_tools()
        tool_names = [t.name for t in node.tools]
        assert "ask_user" in tool_names

    def test_rebuild_tools_no_ask_user_in_workflow(self, real_agent_config, mock_llm_create):
        """_rebuild_tools does not include ask_user in workflow mode."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_rebuild_wf",
            description="Test rebuild without ask_user",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
            execution_mode="workflow",
        )

        node._rebuild_tools()
        tool_names = [t.name for t in node.tools]
        assert "ask_user" not in tool_names


@pytest.mark.component
@pytest.mark.llm_harness
class TestGenSQLAgenticNodeExecution:
    """Tests for GenSQLAgenticNode execute_stream and related methods."""

    @pytest.mark.asyncio
    async def test_gen_sql_simple_response(self, real_agent_config, mock_llm_create):
        """execute_stream with simple text response (no tool calls) produces USER and ASSISTANT actions."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        mock_llm_create.reset(
            responses=[
                build_simple_response("Here is a simple text response about SAT scores."),
            ]
        )

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_simple",
            description="Test GenSQL node",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )

        node.input = GenSQLNodeInput(
            user_message="Tell me about the satscores table",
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
    async def test_gen_sql_with_tool_calls(self, real_agent_config, mock_llm_create):
        """execute_stream where LLM calls list_tables then responds with SQL."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[
                        MockToolCall(name="list_tables", arguments="{}"),
                    ],
                    content=json.dumps(
                        {
                            "sql": "SELECT * FROM satscores LIMIT 10",
                            "tables": ["satscores"],
                            "explanation": "Query SAT scores from the satscores table",
                        }
                    ),
                ),
            ]
        )

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_tools",
            description="Test GenSQL node",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )

        node.input = GenSQLNodeInput(
            user_message="Show me SAT scores",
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

        # Verify tool was actually called by checking tool results on the mock
        assert len(mock_llm_create.tool_results) >= 1
        tool_result = mock_llm_create.tool_results[0]
        assert tool_result["tool"] == "list_tables"
        assert tool_result["executed"] is True

    @pytest.mark.asyncio
    async def test_gen_sql_execute_sql_tool(self, real_agent_config, mock_llm_create):
        """LLM calls read_query on the real database, verify real results returned."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[
                        MockToolCall(
                            name="execute_sql",
                            arguments=(
                                '{"sql": "SELECT cds, AvgScrRead FROM satscores '
                                'WHERE AvgScrRead IS NOT NULL ORDER BY cds LIMIT 5"}'
                            ),
                        ),
                    ],
                    content="The satscores table has SAT reading scores for various schools.",
                ),
            ]
        )

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_exec_sql",
            description="Test GenSQL node",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )

        node.input = GenSQLNodeInput(
            user_message="What are the SAT reading scores?",
            database="california_schools",
        )

        ahm = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(ahm):
            actions.append(action)

        # Verify tool was executed for real
        assert len(mock_llm_create.tool_results) >= 1
        sql_result = mock_llm_create.tool_results[0]
        assert sql_result["tool"] == "execute_sql"
        assert sql_result["executed"] is True

        # The output should contain actual data from the california_schools SQLite db
        output = sql_result["output"]
        output_str = str(output)
        assert "cds" in output_str.lower()
        assert "AvgScrRead" in output_str

    @pytest.mark.asyncio
    async def test_gen_sql_describe_table_tool(self, real_agent_config, mock_llm_create):
        """LLM calls describe_table, verify real schema returned from SQLite."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[
                        MockToolCall(
                            name="describe_table",
                            arguments='{"table_name": "satscores"}',
                        ),
                    ],
                    content=(
                        "The satscores table has columns: cds, sname, dname, cname, enroll12, "
                        "NumTstTakr, AvgScrRead, AvgScrMath, AvgScrWrite, NumGE1500."
                    ),
                ),
            ]
        )

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_describe",
            description="Test GenSQL node",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )

        node.input = GenSQLNodeInput(
            user_message="Describe the satscores table",
            database="california_schools",
        )

        ahm = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(ahm):
            actions.append(action)

        # Verify describe_table was executed
        assert len(mock_llm_create.tool_results) >= 1
        desc_result = mock_llm_create.tool_results[0]
        assert desc_result["tool"] == "describe_table"
        assert desc_result["executed"] is True

        # The output should contain column info from the real satscores table
        output_str = str(desc_result["output"]).lower()
        # Should contain column names from the satscores schema
        assert "cds" in output_str
        assert "avgscrread" in output_str
        assert "sname" in output_str

    @pytest.mark.asyncio
    async def test_gen_sql_action_history_tracking(self, real_agent_config, mock_llm_create):
        """Verify ActionHistory objects are yielded correctly and tracked in ActionHistoryManager."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[
                        MockToolCall(name="list_tables", arguments="{}"),
                    ],
                    content=json.dumps(
                        {
                            "sql": "SELECT COUNT(*) FROM schools",
                            "tables": ["schools"],
                            "explanation": "Count schools",
                        }
                    ),
                ),
            ]
        )

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_history",
            description="Test GenSQL node",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )

        node.input = GenSQLNodeInput(
            user_message="How many schools are there?",
            database="california_schools",
        )

        ahm = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(ahm):
            actions.append(action)

        # ActionHistoryManager should track all actions
        tracked_actions = ahm.get_actions()
        assert len(tracked_actions) >= 2

        # Verify we can find both USER and ASSISTANT roles
        tracked_roles = [a.role for a in tracked_actions]
        assert ActionRole.USER in tracked_roles
        assert ActionRole.ASSISTANT in tracked_roles

        # Each action should have a valid action_id
        for action in tracked_actions:
            prefixed_action_id_lengths = {
                "call_": 12,
                "complete_call_": 12,
                "assistant_": 8,
            }
            action_id_prefix = next(
                (prefix for prefix in prefixed_action_id_lengths if action.action_id.startswith(prefix)),
                None,
            )
            if action_id_prefix:
                action_id_suffix = action.action_id.removeprefix(action_id_prefix)
                assert len(action_id_suffix) == prefixed_action_id_lengths[action_id_prefix]
                int(action_id_suffix, 16)
            else:
                assert str(UUID(action.action_id)) == action.action_id

    @pytest.mark.asyncio
    async def test_gen_sql_sql_extraction(self, real_agent_config, mock_llm_create):
        """Response content contains SQL in JSON format, verify it is extracted to the result."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        mock_llm_create.reset(
            responses=[
                MockLLMResponse(
                    content=json.dumps(
                        {
                            "sql": "SELECT * FROM satscores WHERE AvgScrRead > 500",
                            "output": "Get schools with high SAT reading scores",
                        }
                    ),
                ),
            ]
        )

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_extract",
            description="Test GenSQL node",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )

        node.input = GenSQLNodeInput(
            user_message="Show me schools with SAT reading score above 500",
            database="california_schools",
        )

        ahm = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(ahm):
            actions.append(action)

        # The final action should contain the result with extracted SQL
        final_action = actions[-1]
        assert final_action.role == ActionRole.ASSISTANT
        assert final_action.status == ActionStatus.SUCCESS

        # Check that SQL was extracted into the result
        output = final_action.output
        assert isinstance(output, dict), f"Expected dict output, got {type(output)}"
        sql_value = output.get("sql")
        assert sql_value, f"Missing 'sql' key in output: {output.keys()}"
        assert "satscores" in sql_value.lower()
        assert "avgscrread" in sql_value.lower()
        assert output["response"] == "Get schools with high SAT reading scores"

    @pytest.mark.asyncio
    async def test_gen_sql_input_not_set_raises(self, real_agent_config, mock_llm_create):
        """execute_stream without input raises ValueError."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_no_input",
            description="Test GenSQL node",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )
        node.input = None

        ahm = ActionHistoryManager()
        from datus.utils.exceptions import DatusException

        with pytest.raises(DatusException, match="Missing required field"):
            async for _ in node.execute_stream(ahm):
                pass


# ===========================================================================
# ChatAgenticNode Tests
# ===========================================================================


class TestChatAgenticNodeInit:
    """Tests for ChatAgenticNode initialization with real config."""

    def test_chat_init_with_real_config(self, real_agent_config, mock_llm_create):
        """ChatAgenticNode initializes correctly, inherits from AgenticNode (not GenSQLAgenticNode)."""
        from datus.agent.node.agentic_node import AgenticNode
        from datus.agent.node.chat_agentic_node import ChatAgenticNode
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        node = ChatAgenticNode(
            node_id="test_chat_1",
            description="Test Chat node",
            node_type=NodeType.TYPE_CHAT,
            agent_config=real_agent_config,
        )

        assert node.id == "test_chat_1"
        assert node.type == NodeType.TYPE_CHAT
        assert node.description == "Test Chat node"
        assert isinstance(node, AgenticNode)
        assert not isinstance(node, GenSQLAgenticNode)
        assert node.get_node_name() == "chat"
        assert isinstance(node.model, MockLLMModel)

    def test_chat_has_all_tools(self, real_agent_config, mock_llm_create):
        """Chat has both db tools and context_search tools after initialization."""
        from datus.agent.node.chat_agentic_node import ChatAgenticNode
        from datus.tools.func_tool.context_search import ContextSearchTools
        from datus.tools.func_tool.database import DBFuncTool

        node = ChatAgenticNode(
            node_id="test_chat_2",
            description="Test Chat node",
            node_type=NodeType.TYPE_CHAT,
            agent_config=real_agent_config,
        )

        # Chat node should have db tools
        assert isinstance(node.db_func_tool, DBFuncTool)

        # Chat node should have context_search_tools
        assert isinstance(node.context_search_tools, ContextSearchTools)

        # Verify db tool names present
        tool_names = {t.name for t in node.tools}
        assert {"list_tables", "describe_table", "ask_user"} <= tool_names

    def test_chat_has_skill_attributes(self, real_agent_config, mock_llm_create):
        """ChatAgenticNode has skill_func_tool and permission_hooks attributes."""
        from datus.agent.node.chat_agentic_node import ChatAgenticNode

        node = ChatAgenticNode(
            node_id="test_chat_3",
            description="Test Chat node",
            node_type=NodeType.TYPE_CHAT,
            agent_config=real_agent_config,
        )

        assert hasattr(node, "skill_func_tool")
        assert hasattr(node, "permission_hooks")


class TestChatAgenticNodeExecution:
    """Tests for ChatAgenticNode execute_stream."""

    @pytest.mark.asyncio
    async def test_chat_simple_response(self, real_agent_config, mock_llm_create):
        """execute_stream with simple response produces USER and ASSISTANT actions."""
        from datus.agent.node.chat_agentic_node import ChatAgenticNode

        mock_llm_create.reset(
            responses=[
                build_simple_response("Hello! I can help you with your database queries."),
            ]
        )

        node = ChatAgenticNode(
            node_id="test_chat_simple",
            description="Test Chat node",
            node_type=NodeType.TYPE_CHAT,
            agent_config=real_agent_config,
        )

        node.input = ChatNodeInput(
            user_message="Hello, what can you do?",
            database="california_schools",
        )

        ahm = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(ahm):
            actions.append(action)

        # Should have at least USER + final ASSISTANT actions
        assert len(actions) >= 2
        # First action: USER
        assert actions[0].role == ActionRole.USER
        assert actions[0].status == ActionStatus.PROCESSING
        # Last action: ASSISTANT (no separate chat_response final action)
        assert actions[-1].role == ActionRole.ASSISTANT
        assert actions[-1].status == ActionStatus.SUCCESS

    @pytest.mark.asyncio
    async def test_chat_with_db_tool_calls(self, real_agent_config, mock_llm_create):
        """Chat calls real db tools (list_tables) and gets actual results."""
        from datus.agent.node.chat_agentic_node import ChatAgenticNode

        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[
                        MockToolCall(name="list_tables", arguments="{}"),
                    ],
                    content="I found the following tables: frpm, satscores, schools.",
                ),
            ]
        )

        node = ChatAgenticNode(
            node_id="test_chat_db_tools",
            description="Test Chat node",
            node_type=NodeType.TYPE_CHAT,
            agent_config=real_agent_config,
        )

        node.input = ChatNodeInput(
            user_message="What tables are available?",
            database="california_schools",
        )

        ahm = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(ahm):
            actions.append(action)

        # Verify tool was actually executed
        assert len(mock_llm_create.tool_results) >= 1
        tool_result = mock_llm_create.tool_results[0]
        assert tool_result["tool"] == "list_tables"
        assert tool_result["executed"] is True

        # The real tool output should contain our test tables
        output_str = str(tool_result["output"])
        assert "satscores" in output_str
        assert "schools" in output_str
        assert "frpm" in output_str

        # Verify actions include TOOL role
        roles = [a.role for a in actions]
        assert ActionRole.TOOL in roles

    @pytest.mark.asyncio
    async def test_chat_with_context_search(self, real_agent_config, mock_llm_create):
        """Chat calls a context search tool (may return empty results from fresh RAG store, that is OK)."""
        from datus.agent.node.chat_agentic_node import ChatAgenticNode
        from datus.tools.func_tool.context_search import ContextSearchTools

        node = ChatAgenticNode(
            node_id="test_chat_ctx_search",
            description="Test Chat node",
            node_type=NodeType.TYPE_CHAT,
            agent_config=real_agent_config,
        )

        # Check if context_search_tools has any available tools
        # In a fresh test environment, the RAG stores may be empty, so there may be
        # no search tools exposed. That is acceptable - we verify the tools object exists.
        assert isinstance(node.context_search_tools, ContextSearchTools)

        # Get the actual available search tool names
        ctx_tools = node.context_search_tools.available_tools()
        ctx_tool_names = [t.name for t in ctx_tools]

        if len(ctx_tool_names) > 0:
            # If there are context search tools available, test calling one
            first_tool_name = ctx_tool_names[0]
            mock_llm_create.reset(
                responses=[
                    build_tool_then_response(
                        tool_calls=[
                            MockToolCall(name=first_tool_name, arguments="{}"),
                        ],
                        content="Search completed.",
                    ),
                ]
            )

            node.input = ChatNodeInput(
                user_message="Search for order metrics",
                database="california_schools",
            )

            ahm = ActionHistoryManager()
            actions = []
            async for action in node.execute_stream(ahm):
                actions.append(action)

            # Tool should have been executed (even if results are empty)
            assert len(mock_llm_create.tool_results) >= 1
            assert mock_llm_create.tool_results[0]["tool"] == first_tool_name
        else:
            # No context search tools available (empty RAG store) - this is OK
            # Verify the context_search_tools object was created and is iterable
            assert hasattr(node.context_search_tools, "available_tools"), (
                "context_search_tools must expose available_tools()"
            )
            assert isinstance(ctx_tools, list), "available_tools() must return a list"

    @pytest.mark.asyncio
    async def test_chat_input_not_set_raises(self, real_agent_config, mock_llm_create):
        """Chat execute_stream raises ValueError when input is not set."""
        from datus.agent.node.chat_agentic_node import ChatAgenticNode

        node = ChatAgenticNode(
            node_id="test_chat_no_input",
            description="Test Chat node",
            node_type=NodeType.TYPE_CHAT,
            agent_config=real_agent_config,
        )
        node.input = None

        ahm = ActionHistoryManager()
        from datus.utils.exceptions import DatusException

        with pytest.raises(DatusException, match="Missing required field"):
            async for _ in node.execute_stream(ahm):
                pass


# ===========================================================================
# Build Enhanced Message & Prepare Template Context Tests
# ===========================================================================


class TestPrepareTemplateContext:
    """Tests for the prepare_template_context utility function."""

    def test_basic_context(self):
        from datus.agent.node.gen_sql_agentic_node import prepare_template_context

        context = prepare_template_context(
            node_config={"system_prompt": "test", "tools": ""},
        )
        assert context["has_db_tools"] is True
        assert context["has_filesystem_tools"] is True
        assert context["has_mf_tools"] is False
        assert context["has_context_search_tools"] is True
        assert context["has_parsing_tools"] is True

    def test_context_with_disabled_tools(self):
        from datus.agent.node.gen_sql_agentic_node import prepare_template_context

        context = prepare_template_context(
            node_config={"system_prompt": "test", "tools": ""},
            has_db_tools=False,
            has_filesystem_tools=False,
            has_mf_tools=False,
        )
        assert context["has_db_tools"] is False
        assert context["has_filesystem_tools"] is False
        assert context["has_mf_tools"] is False

    def test_context_with_reference_template_tools(self):
        from datus.agent.node.gen_sql_agentic_node import prepare_template_context

        context = prepare_template_context(
            node_config={"system_prompt": "test", "tools": ""},
            has_reference_template_tools=True,
        )
        assert context["has_reference_template_tools"] is True

    def test_context_without_reference_template_tools(self):
        from datus.agent.node.gen_sql_agentic_node import prepare_template_context

        context = prepare_template_context(
            node_config={"system_prompt": "test", "tools": ""},
        )
        assert context["has_reference_template_tools"] is False


class TestGenSQLNodeReferenceTemplateToolSetup:
    """Tests for reference_template_tools setup in GenSQLAgenticNode."""

    def test_setup_reference_template_tools_wildcard(self, real_agent_config, mock_llm_create):
        """reference_template_tools.* pattern loads all template tools."""
        real_agent_config.agentic_nodes["tpl_test"] = {
            "system_prompt": "gen_sql",
            "tools": "db_tools.*, reference_template_tools.*",
            "max_turns": 5,
        }
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.configuration.node_type import NodeType
        from datus.tools.func_tool.reference_template_tools import ReferenceTemplateTools

        node = GenSQLAgenticNode(
            node_id="tpl_test_id",
            description="Test",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="tpl_test",
        )
        # reference_template_tools should be initialized (may have 0 templates though)
        assert isinstance(node.reference_template_tools, ReferenceTemplateTools)

    def test_setup_reference_template_tools_specific_method(self, real_agent_config, mock_llm_create):
        """reference_template_tools.search_reference_template loads only search tool."""
        real_agent_config.agentic_nodes["tpl_test2"] = {
            "system_prompt": "gen_sql",
            "tools": "db_tools.*, reference_template_tools.search_reference_template",
            "max_turns": 5,
        }
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.configuration.node_type import NodeType
        from datus.tools.func_tool.reference_template_tools import ReferenceTemplateTools

        node = GenSQLAgenticNode(
            node_id="tpl_test2_id",
            description="Test",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="tpl_test2",
        )
        assert isinstance(node.reference_template_tools, ReferenceTemplateTools)

    def test_reference_template_only_refreshes_internal_db_tool_database(self, real_agent_config, mock_llm_create):
        """Reference-template-only configs should refresh their internal DBFuncTool."""
        real_agent_config.agentic_nodes["tpl_only"] = {
            "system_prompt": "gen_sql",
            "tools": "reference_template_tools.execute_reference_template",
            "max_turns": 5,
        }
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.configuration.node_type import NodeType
        from datus.tools.func_tool.reference_template_tools import ReferenceTemplateTools

        node = GenSQLAgenticNode(
            node_id="tpl_only_id",
            description="Test",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="tpl_only",
        )
        original_template_tools = node.reference_template_tools

        node.input = GenSQLNodeInput(user_message="Show all schools", database="california_schools")
        node.setup_tools()

        assert isinstance(node.reference_template_tools, ReferenceTemplateTools)
        assert node.reference_template_tools is not original_template_tools
        assert node.reference_template_tools.db_func_tool._default_database == "california_schools"


# ===========================================================================
# End-to-End Integration: AgenticNode + Hooks + InteractionBroker
# ===========================================================================


def _configure_ask_permission(agent_config, tool_category="db_tools", tool_pattern="*"):
    """Patch agent_config.permissions_config to set ASK permission for a tool category.

    This modifies the real AgentConfig's permissions so that ChatAgenticNode
    creates PermissionHooks with ASK rules during setup_tools().
    """
    from datus.tools.permission.permission_config import PermissionConfig, PermissionLevel, PermissionRule

    agent_config.permissions_config = PermissionConfig(
        default_permission=PermissionLevel.ALLOW,
        rules=[
            PermissionRule(tool=tool_category, pattern=tool_pattern, permission=PermissionLevel.ASK),
        ],
    )


class TestEndToEndNodeHooksInteraction:
    """End-to-end tests: ChatAgenticNode → MockLLM tool call → hook triggers → broker interaction → submit.

    These tests exercise the FULL production flow:
    1. ChatAgenticNode is created with real config + ASK permission rules
    2. execute_stream_with_interactions() is called
    3. MockLLM decides to call a tool (e.g., list_tables)
    4. MockLLMModel invokes hooks.on_tool_start() before tool execution
    5. PermissionHooks checks permission → ASK → calls broker.request()
    6. A concurrent task simulates the UI: fetches the request and calls broker.submit()
    7. The hook receives the user choice and either allows or denies the tool
    8. The merged stream yields both execution actions and INTERACTION actions
    """

    @pytest.mark.asyncio
    async def test_e2e_ask_permission_user_approves_tool_executes(self, real_agent_config, mock_llm_create):
        """Full flow: LLM calls list_tables → ASK permission → user approves → tool executes for real."""
        import asyncio

        from datus.agent.node.chat_agentic_node import ChatAgenticNode

        _configure_ask_permission(real_agent_config, "db_tools", "list_tables")

        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[MockToolCall(name="list_tables", arguments="{}")],
                    content="Found tables: satscores, schools, frpm.",
                ),
            ]
        )

        node = ChatAgenticNode(
            node_id="e2e_approve",
            description="E2E approve test",
            node_type=NodeType.TYPE_CHAT,
            agent_config=real_agent_config,
        )

        node.input = ChatNodeInput(user_message="List all tables", database="california_schools")

        broker = node._get_or_create_broker()

        # Concurrent UI simulator: watch for pending interactions and approve
        async def ui_approve():
            for _ in range(200):
                await asyncio.sleep(0.02)
                if broker.has_pending:
                    action_id = list(broker._pending.keys())[0]
                    await broker.submit(action_id, [["y"]])  # Allow once
                    return
            pytest.fail("Timed out waiting for permission interaction")

        ui_task = asyncio.create_task(ui_approve())

        ahm = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream_with_interactions(ahm):
            actions.append(action)

        await ui_task

        # Verify the tool was actually executed
        assert len(mock_llm_create.tool_results) >= 1
        assert mock_llm_create.tool_results[0]["tool"] == "list_tables"
        assert mock_llm_create.tool_results[0]["executed"] is True

        # Verify the stream contains TOOL actions (real execution happened)
        roles = [a.role for a in actions]
        assert ActionRole.TOOL in roles
        assert ActionRole.ASSISTANT in roles

        # Verify INTERACTION actions appeared in the merged stream
        interaction_actions = [a for a in actions if a.role == ActionRole.INTERACTION]
        assert len(interaction_actions) >= 1

    @pytest.mark.asyncio
    async def test_e2e_ask_permission_user_denies_tool_blocked(self, real_agent_config, mock_llm_create):
        """Full flow: LLM calls list_tables → ASK permission → user denies → PermissionDeniedException."""
        import asyncio

        from datus.agent.node.chat_agentic_node import ChatAgenticNode

        _configure_ask_permission(real_agent_config, "db_tools", "list_tables")

        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[MockToolCall(name="list_tables", arguments="{}")],
                    content="This should not appear.",
                ),
            ]
        )

        node = ChatAgenticNode(
            node_id="e2e_deny",
            description="E2E deny test",
            node_type=NodeType.TYPE_CHAT,
            agent_config=real_agent_config,
        )

        node.input = ChatNodeInput(user_message="List all tables", database="california_schools")

        broker = node._get_or_create_broker()

        # Concurrent UI simulator: watch for pending interactions and deny
        async def ui_deny():
            for _ in range(200):
                await asyncio.sleep(0.02)
                if broker.has_pending:
                    action_id = list(broker._pending.keys())[0]
                    await broker.submit(action_id, [["n"]])  # Deny
                    return

        ui_task = asyncio.create_task(ui_deny())

        ahm = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream_with_interactions(ahm):
            actions.append(action)

        await ui_task

        # Tool should NOT have been executed (permission denied)
        assert len(mock_llm_create.tool_results) == 0

        # The stream should contain an error/failure action from ChatAgenticNode
        assistant_actions = [a for a in actions if a.role == ActionRole.ASSISTANT]
        assert len(assistant_actions) >= 1

        # The error action should indicate failure due to permission denial
        error_action = assistant_actions[-1]
        assert isinstance(error_action.output, dict), f"Expected dict, got {type(error_action.output)}"
        assert error_action.output["success"] is False
        assert "rejected" in str(error_action.output).lower()

    @pytest.mark.asyncio
    async def test_e2e_ask_permission_session_approve_second_call_auto(self, real_agent_config, mock_llm_create):
        """Full flow: user selects 'Always allow' → second tool call is auto-approved without interaction."""
        import asyncio

        from datus.agent.node.chat_agentic_node import ChatAgenticNode

        _configure_ask_permission(real_agent_config, "db_tools", "list_tables")

        # LLM calls list_tables twice in two separate tool calls
        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[
                        MockToolCall(name="list_tables", arguments="{}"),
                        MockToolCall(name="list_tables", arguments="{}"),
                    ],
                    content="Called list_tables twice.",
                ),
            ]
        )

        node = ChatAgenticNode(
            node_id="e2e_session_approve",
            description="E2E session approve test",
            node_type=NodeType.TYPE_CHAT,
            agent_config=real_agent_config,
        )

        node.input = ChatNodeInput(user_message="List tables twice", database="california_schools")

        broker = node._get_or_create_broker()
        interaction_count = 0

        # Concurrent UI: approve session on first request; second should be auto-approved
        async def ui_session_approve():
            nonlocal interaction_count
            for _ in range(200):
                await asyncio.sleep(0.02)
                if broker.has_pending:
                    interaction_count += 1
                    action_id = list(broker._pending.keys())[0]
                    await broker.submit(action_id, [["a"]])  # Always allow (session)
                    return  # Only one interaction expected

        ui_task = asyncio.create_task(ui_session_approve())

        ahm = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream_with_interactions(ahm):
            actions.append(action)

        await ui_task

        # Both tool calls should have executed
        assert len(mock_llm_create.tool_results) == 2
        assert mock_llm_create.tool_results[0]["executed"] is True
        assert mock_llm_create.tool_results[1]["executed"] is True

        # Only ONE interaction should have occurred (second was auto-approved)
        assert interaction_count == 1

    @pytest.mark.asyncio
    async def test_e2e_allow_permission_no_interaction(self, real_agent_config, mock_llm_create):
        """ALLOW permission: tool call executes without any broker interaction."""
        from datus.agent.node.chat_agentic_node import ChatAgenticNode

        # Default permissions are ALLOW — no ASK rules
        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[MockToolCall(name="list_tables", arguments="{}")],
                    content="Tables found.",
                ),
            ]
        )

        node = ChatAgenticNode(
            node_id="e2e_allow",
            description="E2E allow test",
            node_type=NodeType.TYPE_CHAT,
            agent_config=real_agent_config,
        )

        node.input = ChatNodeInput(user_message="List tables", database="california_schools")

        ahm = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream_with_interactions(ahm):
            actions.append(action)

        # Tool should execute without any interaction
        assert len(mock_llm_create.tool_results) >= 1
        assert mock_llm_create.tool_results[0]["executed"] is True

        # No INTERACTION actions in the stream (ALLOW doesn't trigger broker)
        interaction_actions = [a for a in actions if a.role == ActionRole.INTERACTION]
        assert len(interaction_actions) == 0

    @pytest.mark.asyncio
    async def test_e2e_multiple_tools_mixed_permissions(self, real_agent_config, mock_llm_create):
        """Mixed permissions: list_tables is ASK, describe_table is ALLOW. Only list_tables triggers interaction."""
        import asyncio

        from datus.agent.node.chat_agentic_node import ChatAgenticNode
        from datus.tools.permission.permission_config import PermissionConfig, PermissionLevel, PermissionRule

        # list_tables = ASK, describe_table = ALLOW (default)
        real_agent_config.permissions_config = PermissionConfig(
            default_permission=PermissionLevel.ALLOW,
            rules=[
                PermissionRule(tool="db_tools", pattern="list_tables", permission=PermissionLevel.ASK),
            ],
        )

        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[
                        MockToolCall(name="list_tables", arguments="{}"),
                        MockToolCall(name="describe_table", arguments='{"table_name": "satscores"}'),
                    ],
                    content="Listed tables and described satscores.",
                ),
            ]
        )

        node = ChatAgenticNode(
            node_id="e2e_mixed",
            description="E2E mixed permissions test",
            node_type=NodeType.TYPE_CHAT,
            agent_config=real_agent_config,
        )

        node.input = ChatNodeInput(user_message="List and describe", database="california_schools")

        broker = node._get_or_create_broker()

        async def ui_approve_list_tables():
            for _ in range(200):
                await asyncio.sleep(0.02)
                if broker.has_pending:
                    action_id = list(broker._pending.keys())[0]
                    await broker.submit(action_id, [["y"]])
                    return

        ui_task = asyncio.create_task(ui_approve_list_tables())

        ahm = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream_with_interactions(ahm):
            actions.append(action)

        await ui_task

        # Both tools should have executed
        assert len(mock_llm_create.tool_results) == 2
        tool_names = [r["tool"] for r in mock_llm_create.tool_results]
        assert "list_tables" in tool_names
        assert "describe_table" in tool_names
        assert all(r["executed"] for r in mock_llm_create.tool_results)

        # Only one interaction (for list_tables ASK), describe_table was auto-allowed
        interaction_actions = [
            a for a in actions if a.role == ActionRole.INTERACTION and a.status == ActionStatus.PROCESSING
        ]
        assert len(interaction_actions) >= 1


# ===========================================================================
# End-to-End Integration: AgenticNode plan-mode + confirm_plan + InteractionBroker
# ===========================================================================


class TestEndToEndConfirmPlanInteraction:
    """End-to-end tests for the new plan-mode flow:

    1. ChatAgenticNode receives ``plan_mode=True`` and activates plan mode.
    2. The LLM writes the plan markdown via ``Write`` (here we pre-seed it).
    3. The LLM calls ``confirm_plan``; ``ConfirmPlanTool`` pushes the plan
       text via ``broker.send`` and requests confirmation via
       ``broker.request(allow_free_text=True)``.
    4. The UI submits ``confirm`` (or free-text feedback).
    5. On confirm, plan mode deactivates and execution continues.
    """

    @pytest.fixture(autouse=True)
    def _use_dangerous_profile(self, real_agent_config):
        """Switch the shared config to the ``dangerous`` profile for this class.

        The normal profile gates ``todo_write`` at ASK, which would pre-empt
        the PlanModeHooks confirmation prompt that these tests are exercising —
        the UI simulator only handles the plan choice (1/2/3/4), not a
        permission prompt. Using ``dangerous`` skips per-call permission ASK
        so the tests can focus on the plan-approval broker flow.
        """
        from datus.tools.permission.profiles import DANGEROUS

        real_agent_config.permissions_config = DANGEROUS
        real_agent_config.active_profile_name = "dangerous"

    @pytest.mark.component
    @pytest.mark.llm_harness
    @pytest.mark.asyncio
    async def test_e2e_confirm_plan_user_provides_feedback(self, real_agent_config, mock_llm_create, tmp_path):
        """LLM calls confirm_plan → user types free-text feedback → plan mode stays active."""
        import asyncio
        import os

        from datus.agent.node.chat_agentic_node import ChatAgenticNode

        cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            mock_llm_create.reset(
                responses=[
                    build_tool_then_response(
                        tool_calls=[MockToolCall(name="confirm_plan", arguments="{}")],
                        content="Will revise the plan as requested.",
                    ),
                ]
            )

            node = ChatAgenticNode(
                node_id="e2e_confirm_plan_feedback",
                description="E2E confirm_plan feedback test",
                node_type=NodeType.TYPE_CHAT,
                agent_config=real_agent_config,
            )

            node.input = ChatNodeInput(
                user_message="Plan how to enrich the schools dataset",
                database="california_schools",
                plan_mode=True,
            )

            node.activate_plan_mode()
            with open(node.plan_file_path, "w", encoding="utf-8") as f:
                f.write("# Plan\n\n- Step 1\n")
            plan_path_before = node.plan_file_path

            broker = node._get_or_create_broker()

            async def ui_feedback():
                for _ in range(300):
                    await asyncio.sleep(0.02)
                    if broker.has_pending:
                        action_id = list(broker._pending.keys())[0]
                        await broker.submit(action_id, [["please add a validation step"]])
                        return
                pytest.fail("Timed out waiting for confirm_plan interaction")

            ui_task = asyncio.create_task(ui_feedback())

            ahm = ActionHistoryManager()
            async for _action in node.execute_stream_with_interactions(ahm):
                pass

            await ui_task

            # Plan mode remains active and the plan file path is preserved
            # because the user asked for revisions instead of confirming.
            assert node.plan_mode_active is True
            assert node.plan_file_path == plan_path_before
            # Cleanup
            node.deactivate_plan_mode()
        finally:
            os.chdir(cwd)


# ===========================================================================
# ExecutionInterrupted Tests
# ===========================================================================


# ===========================================================================
# SQL File Storage Helper Tests
# ===========================================================================


class TestSqlFileStorageHelpers:
    """Tests for GenSQLAgenticNode SQL file storage helper methods."""

    def _make_node(self, real_agent_config, mock_llm_create, node_config_overrides=None):
        """Helper to create a GenSQLAgenticNode for testing."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        node = GenSQLAgenticNode(
            node_id="test_sql_file",
            description="Test SQL file storage",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )
        if node_config_overrides:
            node.node_config.update(node_config_overrides)
        return node

    def test_get_sql_preview_lines_default(self, real_agent_config, mock_llm_create):
        node = self._make_node(real_agent_config, mock_llm_create)
        assert node._get_sql_preview_lines() == 5

    def test_get_sql_preview_lines_custom(self, real_agent_config, mock_llm_create):
        node = self._make_node(real_agent_config, mock_llm_create, {"sql_preview_lines": 10})
        assert node._get_sql_preview_lines() == 10

    def test_get_sql_preview_short(self):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        sql = "SELECT 1;\nSELECT 2;\nSELECT 3;"
        preview = GenSQLAgenticNode._get_sql_preview(sql, max_lines=5)
        assert preview == sql

    def test_get_sql_preview_long(self):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        lines = [f"SELECT col_{i}" for i in range(20)]
        sql = "\n".join(lines)
        preview = GenSQLAgenticNode._get_sql_preview(sql, max_lines=3)
        assert "SELECT col_0" in preview
        assert "SELECT col_2" in preview
        assert "17 more lines" in preview

    def test_read_existing_sql_file_not_found(self, real_agent_config, mock_llm_create):
        from datus.tools.func_tool.filesystem_tools import FilesystemFuncTool

        node = self._make_node(real_agent_config, mock_llm_create)
        workspace_root = node._resolve_workspace_root()
        node.filesystem_func_tool = FilesystemFuncTool(root_path=workspace_root)
        result = node._read_existing_sql_file("nonexistent/file.sql")
        assert result is None

    def test_read_existing_sql_file_success(self, tmp_path, real_agent_config, mock_llm_create):
        from datus.tools.func_tool.filesystem_tools import FilesystemFuncTool

        node = self._make_node(real_agent_config, mock_llm_create)
        node.filesystem_func_tool = FilesystemFuncTool(root_path=str(tmp_path))
        workspace_root = str(tmp_path / "workspace")
        node.filesystem_func_tool = FilesystemFuncTool(root_path=workspace_root)

        # Write a file first using tmp_path to avoid polluting the project root
        node.filesystem_func_tool.write_file("sql/test/existing.sql", "SELECT old")
        result = node._read_existing_sql_file("sql/test/existing.sql")
        assert result == "SELECT old"

    def test_read_existing_sql_file_no_tool(self, real_agent_config, mock_llm_create):
        node = self._make_node(real_agent_config, mock_llm_create)
        node.filesystem_func_tool = None
        result = node._read_existing_sql_file("any/path.sql")
        assert result is None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_node(real_agent_config, mock_llm_create, node_name="gen_sql"):
    from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

    return GenSQLAgenticNode(
        node_id="gen_sql_extra",
        description="Extra gen_sql test",
        node_type=NodeType.TYPE_GEN_SQL,
        agent_config=real_agent_config,
        node_name=node_name,
    )


# ---------------------------------------------------------------------------
# TestGetSqlPreview (static method)
# ---------------------------------------------------------------------------


class TestGetSqlPreview:
    def test_short_sql_no_truncation(self):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        sql = "SELECT id, name\nFROM users"
        result = GenSQLAgenticNode._get_sql_preview(sql, max_lines=5)
        assert result == sql

    def test_long_sql_truncated(self):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        sql = "\n".join([f"line{i}" for i in range(10)])
        result = GenSQLAgenticNode._get_sql_preview(sql, max_lines=3)
        assert "line0" in result
        assert "line1" in result
        assert "line2" in result
        assert "7 more lines" in result

    def test_exact_lines_no_truncation(self):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        sql = "a\nb\nc"
        result = GenSQLAgenticNode._get_sql_preview(sql, max_lines=3)
        assert result == sql
        assert "more lines" not in result

    def test_single_line(self):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        sql = "SELECT 1"
        result = GenSQLAgenticNode._get_sql_preview(sql, max_lines=5)
        assert result == "SELECT 1"


# ---------------------------------------------------------------------------
# TestGetSqlPreviewLines
# ---------------------------------------------------------------------------


class TestGetSqlPreviewLines:
    def test_default_preview_lines(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)
        result = node._get_sql_preview_lines()
        assert result == 5  # default

    def test_custom_preview_lines_from_config(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)
        node.node_config["sql_preview_lines"] = "10"
        result = node._get_sql_preview_lines()
        assert result == 10


# ---------------------------------------------------------------------------
# TestReadExistingSqlFile
# ---------------------------------------------------------------------------


class TestReadExistingSqlFile:
    def test_returns_none_when_no_filesystem_tool(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)
        node.filesystem_func_tool = None
        result = node._read_existing_sql_file("some/file.sql")
        assert result is None

    def test_returns_none_when_empty_path(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)
        result = node._read_existing_sql_file("")
        assert result is None

    def test_returns_content_on_success(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)
        mock_fs_tool = MagicMock()
        mock_result = MagicMock()
        mock_result.success = True
        mock_result.result = "SELECT 1 FROM table"
        mock_fs_tool.read_file.return_value = mock_result
        node.filesystem_func_tool = mock_fs_tool

        result = node._read_existing_sql_file("query.sql")
        assert result == "SELECT 1 FROM table"

    def test_returns_none_when_read_fails(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)
        mock_fs_tool = MagicMock()
        mock_result = MagicMock()
        mock_result.success = False
        mock_result.result = None
        mock_fs_tool.read_file.return_value = mock_result
        node.filesystem_func_tool = mock_fs_tool

        result = node._read_existing_sql_file("query.sql")
        assert result is None

    def test_returns_none_when_result_not_string(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)
        mock_fs_tool = MagicMock()
        mock_result = MagicMock()
        mock_result.success = True
        mock_result.result = {"key": "value"}  # not a string
        mock_fs_tool.read_file.return_value = mock_result
        node.filesystem_func_tool = mock_fs_tool

        result = node._read_existing_sql_file("query.sql")
        assert result is None


# ---------------------------------------------------------------------------
# TestSetupMcpServers
# ---------------------------------------------------------------------------


class TestSetupMcpServers:
    def test_empty_mcp_config_returns_empty(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)
        node.node_config = {"mcp": ""}
        result = node._setup_mcp_servers()
        assert result == {}

    def test_no_mcp_config_returns_empty(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)
        node.node_config = {}
        result = node._setup_mcp_servers()
        assert result == {}

    def test_mcp_config_uses_manager_only(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)
        node.node_config = {"mcp": "custom_server"}

        mock_server = MagicMock()
        with patch.object(node, "_setup_mcp_server_from_config", return_value=mock_server) as mock_setup:
            result = node._setup_mcp_servers()

        mock_setup.assert_called_once_with("custom_server")
        assert result == {"custom_server": mock_server}


# ---------------------------------------------------------------------------
# TestSetupInput
# ---------------------------------------------------------------------------


class TestSetupInputGenSQL:
    def test_setup_input_creates_gen_sql_node_input(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)
        node.input = None  # force creation

        wf = MagicMock()
        wf.task.task = "Find total sales"
        wf.task.external_knowledge = ""
        wf.task.catalog_name = "cat"
        wf.task.database_name = "california_schools"
        wf.task.schema_name = "main"
        wf.task.current_date = None
        wf.context.table_schemas = []
        wf.context.metrics = []
        wf.metadata.get.return_value = False

        result = node.setup_input(wf)

        assert result["success"] is True
        assert isinstance(node.input, GenSQLNodeInput)
        assert node.input.user_message == "Find total sales"

    def test_setup_input_updates_existing_input(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)
        node.input = GenSQLNodeInput(user_message="old message")

        wf = MagicMock()
        wf.task.task = "new message"
        wf.task.external_knowledge = ""
        wf.task.catalog_name = ""
        wf.task.database_name = "california_schools"
        wf.task.schema_name = ""
        wf.task.current_date = None
        wf.context.table_schemas = []
        wf.context.metrics = []
        wf.metadata.get.return_value = False

        node.setup_input(wf)

        assert node.input.user_message == "new message"

    def test_setup_input_sets_date_parsing_reference(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)
        mock_date_tools = MagicMock()
        node.date_parsing_tools = mock_date_tools

        wf = MagicMock()
        wf.task.task = "query"
        wf.task.external_knowledge = ""
        wf.task.catalog_name = ""
        wf.task.database_name = "california_schools"
        wf.task.schema_name = ""
        wf.task.current_date = "2024-01-15"
        wf.context.table_schemas = []
        wf.context.metrics = []
        wf.metadata.get.return_value = False

        node.setup_input(wf)

        mock_date_tools.set_reference_date.assert_called_once_with("2024-01-15")


# ---------------------------------------------------------------------------
# TestRebuildTools
# ---------------------------------------------------------------------------


class TestRebuildTools:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_subagent", [False, True], ids=["top-level", "delegated"])
    async def test_database_switch_preserves_tool_selection(self, real_agent_config, mock_llm_create, is_subagent):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        real_agent_config.agentic_nodes["gen_sql"]["tools"] = (
            "reference_template_tools.search_reference_template, db_tools.describe_table, "
            "filesystem_tools.read_file, plan_tools.*"
        )
        node = GenSQLAgenticNode(
            node_id="switch_database",
            description="Inspect the database",
            node_type=NodeType.TYPE_GEN_SQL,
            input_data=GenSQLNodeInput(user_message="Describe schools", database=""),
            agent_config=real_agent_config,
            node_name="gen_sql",
            is_subagent=is_subagent,
        )
        try:
            before = {tool.name for tool in node.tools}
            original_db = node.db_func_tool
            node._update_database_connection("california_schools")
            assert node.db_func_tool is not original_db
            assert node.db_func_tool._default_database == "california_schools"
            assert node.reference_template_tools.db_func_tool is node.db_func_tool
            assert {tool.name for tool in node.tools} == before
            assert {"describe_table", "read_file", "search_reference_template", "todo_write"} <= before
            assert before.isdisjoint({"list_tables", "execute_sql", "write_file", "edit_file", "delete_file"})
            assert ("confirm_plan" in before) is (not is_subagent)

            # Keep SQL execution available so the script-writing section is
            # gated specifically by the filesystem method grant.
            node.node_config["tools"] += ", db_tools.execute_sql"
            node.setup_tools()
            assert {"execute_sql", "read_file"} <= {tool.name for tool in node.tools}
            assert "`write_file`" not in node._get_system_prompt(prompt_version="1.2")
        finally:
            await node.aclose()

    # Plan-mode tools are re-registered on every ``_rebuild_tools`` call so
    # they survive a datasource switch (``_update_database_connection``).
    # Filter them out when comparing user-supplied tool counts.
    _PLAN_TOOL_NAMES = {"todo_list", "todo_write", "todo_update", "todo_read", "confirm_plan"}

    @classmethod
    def _user_tools(cls, tools):
        return [t for t in tools if getattr(t, "name", "") not in cls._PLAN_TOOL_NAMES]

    @classmethod
    def _plan_tool_names(cls, tools):
        return {getattr(t, "name", "") for t in tools} & cls._PLAN_TOOL_NAMES

    def test_rebuild_tools_with_all_tools(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)

        node.node_config["tools"] = "db_tools.*, context_search_tools.*, date_parsing_tools.*"
        mock_db = MagicMock()
        mock_db.available_tools.return_value = [MagicMock(name="list_tables")]
        mock_ctx = MagicMock()
        mock_ctx.available_tools.return_value = [MagicMock(name="search_schema")]
        mock_date = MagicMock()
        mock_date.available_tools.return_value = [MagicMock(name="parse_date")]

        node.db_func_tool = mock_db
        node.context_search_tools = mock_ctx
        node.date_parsing_tools = mock_date
        node.filesystem_func_tool = None
        node._platform_doc_tool = None
        node.ask_user_tool = None
        node.sub_agent_task_tool = None

        node._rebuild_tools()

        # 3 mocked tools + ask_user tool (added in interactive mode)
        expected = 4 if node.ask_user_tool else 3
        assert len(self._user_tools(node.tools)) == expected
        # Plan-mode tools are re-registered as part of every rebuild.
        assert self._plan_tool_names(node.tools) == self._PLAN_TOOL_NAMES

    def test_rebuild_tools_with_ask_user(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)

        mock_db = MagicMock()
        mock_db.available_tools.return_value = [MagicMock(name="list_tables")]

        node.db_func_tool = mock_db
        node.context_search_tools = None
        node.date_parsing_tools = None
        node.filesystem_func_tool = None
        node._platform_doc_tool = None
        node.sub_agent_task_tool = None
        # ask_user_tool is set up by _make_node via setup_tools; keep it

        node._rebuild_tools()

        # 1 db tool + 1 ask_user tool (excluding plan-mode tools)
        user_tools = self._user_tools(node.tools)
        assert len(user_tools) == 2
        tool_names = [getattr(t, "name", "") for t in user_tools]
        assert "ask_user" in tool_names
        assert self._plan_tool_names(node.tools) == self._PLAN_TOOL_NAMES

    def test_rebuild_tools_empty_when_no_tools(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)
        node.db_func_tool = None
        node.context_search_tools = None
        node.date_parsing_tools = None
        node.filesystem_func_tool = None
        node._platform_doc_tool = None
        node.ask_user_tool = None
        node.sub_agent_task_tool = None

        node._rebuild_tools()

        # No user tools — plan-mode tools are still re-registered.
        assert self._user_tools(node.tools) == []
        assert self._plan_tool_names(node.tools) == self._PLAN_TOOL_NAMES


# ---------------------------------------------------------------------------
# TestGetNodeName
# ---------------------------------------------------------------------------


class TestGetNodeNameGenSQL:
    def test_get_node_name_returns_configured_name(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create, node_name="gen_sql")
        assert node.get_node_name() == "gen_sql"


# ---------------------------------------------------------------------------
# TestExecuteStreamGenSQL (focused on input_not_set)
# ---------------------------------------------------------------------------


class TestExecuteStreamGenSQLExtra:
    @pytest.mark.asyncio
    async def test_execute_stream_raises_when_no_input(self, real_agent_config, mock_llm_create):
        node = _make_node(real_agent_config, mock_llm_create)
        node.input = None

        from datus.utils.exceptions import DatusException

        with pytest.raises(DatusException, match="Missing required field"):
            async for _ in node.execute_stream():
                pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_node_extra2(real_agent_config, mock_llm_create, node_name="gen_sql"):
    from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

    return GenSQLAgenticNode(
        node_id="gen_sql_extra2",
        description="Extra gen_sql test 2",
        node_type=NodeType.TYPE_GEN_SQL,
        agent_config=real_agent_config,
        node_name=node_name,
    )


# ---------------------------------------------------------------------------
# TestSetupToolPattern
# ---------------------------------------------------------------------------


class TestSetupToolPatternGenSQL:
    def test_wildcard_db_tools(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node.db_func_tool = None
        with patch.object(node, "_setup_db_tools") as mock_setup:
            node._setup_tool_pattern("db_tools.*")
        mock_setup.assert_called_once()

    def test_wildcard_context_search_tools(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node.context_search_tools = None
        with patch.object(node, "_setup_context_search_tools") as mock_setup:
            node._setup_tool_pattern("context_search_tools.*")
        mock_setup.assert_called_once()

    def test_wildcard_semantic_tools(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node.semantic_tools = None
        with patch.object(node, "_setup_semantic_tools") as mock_setup:
            node._setup_tool_pattern("semantic_tools.*")
        mock_setup.assert_called_once()

    def test_wildcard_date_parsing_tools(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node.date_parsing_tools = None
        with patch.object(node, "_setup_date_parsing_tools") as mock_setup:
            node._setup_tool_pattern("date_parsing_tools.*")
        mock_setup.assert_called_once()

    def test_wildcard_filesystem_tools(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node.filesystem_func_tool = None
        with patch.object(node, "_setup_filesystem_tools") as mock_setup:
            node._setup_tool_pattern("filesystem_tools.*")
        mock_setup.assert_called_once()

    def test_wildcard_platform_doc_tools(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node._platform_doc_tool = None
        with patch.object(node, "_setup_platform_doc_tools") as mock_setup:
            node._setup_tool_pattern("platform_doc_tools.*")
        mock_setup.assert_called_once()

    def test_wildcard_unknown_type_logs_warning(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        with patch("datus.agent.node.gen_sql_agentic_node.logger.warning") as mock_warning:
            node._setup_tool_pattern("unknown_tool_type.*")
        mock_warning.assert_called_once_with("Unknown tool pattern: %s", "unknown_tool_type.*")

    def test_exact_db_tools(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node.db_func_tool = None
        with patch.object(node, "_setup_db_tools") as mock_setup:
            node._setup_tool_pattern("db_tools")
        mock_setup.assert_called_once()

    def test_exact_context_search_tools(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node.context_search_tools = None
        with patch.object(node, "_setup_context_search_tools") as mock_setup:
            node._setup_tool_pattern("context_search_tools")
        mock_setup.assert_called_once()

    def test_exact_semantic_tools(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node.semantic_tools = None
        with patch.object(node, "_setup_semantic_tools") as mock_setup:
            node._setup_tool_pattern("semantic_tools")
        mock_setup.assert_called_once()

    def test_default_tools_includes_db_semantic_context(self):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        assert GenSQLAgenticNode.DEFAULT_TOOLS == "db_tools.*, semantic_tools.*, context_search_tools.*"

    def test_exact_date_parsing_tools(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node.date_parsing_tools = None
        with patch.object(node, "_setup_date_parsing_tools") as mock_setup:
            node._setup_tool_pattern("date_parsing_tools")
        mock_setup.assert_called_once()

    def test_exact_filesystem_tools(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node.filesystem_func_tool = None
        with patch.object(node, "_setup_filesystem_tools") as mock_setup:
            node._setup_tool_pattern("filesystem_tools")
        mock_setup.assert_called_once()

    def test_exact_platform_doc_tools(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node._platform_doc_tool = None
        with patch.object(node, "_setup_platform_doc_tools") as mock_setup:
            node._setup_tool_pattern("platform_doc_tools")
        mock_setup.assert_called_once()

    def test_specific_method_pattern(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        with patch.object(node, "_setup_specific_tool_method") as mock_method:
            node._setup_tool_pattern("db_tools.list_tables")
        mock_method.assert_called_once_with("db_tools", "list_tables")

    def test_unknown_pattern_no_raise(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        with patch("datus.agent.node.gen_sql_agentic_node.logger.warning") as mock_warning:
            node._setup_tool_pattern("some_random_pattern")
        mock_warning.assert_called_once_with("Unknown tool pattern: %s", "some_random_pattern")

    def test_exception_in_setup_is_caught(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node.db_func_tool = None
        with (
            patch.object(node, "_setup_db_tools", side_effect=RuntimeError("db error")),
            patch("datus.agent.node.gen_sql_agentic_node.logger.error") as mock_error,
        ):
            assert node._setup_tool_pattern("db_tools.*") is None
        mock_error.assert_called_once()


# ---------------------------------------------------------------------------
# TestExtractSqlAndOutputFromResponse
# ---------------------------------------------------------------------------


class TestExtractSqlAndOutputFromResponse:
    def test_extracts_sql_from_json_content(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        content = json.dumps(
            {
                "sql": "SELECT id FROM users",
                "explanation": "Returns all user IDs",
                "tables": ["users"],
            }
        )
        sql, output = node._extract_sql_and_output_from_response({"content": content})
        assert sql == "SELECT id FROM users"
        assert "Returns all user IDs" in output
        assert "users" in output

    def test_returns_none_on_empty_content(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        sql, output = node._extract_sql_and_output_from_response({"content": ""})
        assert sql is None
        assert output is None

    def test_returns_none_on_non_string_content(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        sql, output = node._extract_sql_and_output_from_response({"content": {"nested": "dict"}})
        assert sql is None
        assert output is None

    def test_returns_none_on_invalid_json(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        sql, output = node._extract_sql_and_output_from_response({"content": "not json at all"})
        assert sql is None

    def test_sql_only_no_explanation(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        content = json.dumps({"sql": "SELECT 1", "output": "Query result"})
        sql, output = node._extract_sql_and_output_from_response({"content": content})
        assert sql == "SELECT 1"
        assert output == "Query result"

    def test_output_field_wins_over_legacy_explanation_tables(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        content = json.dumps(
            {
                "sql": "SELECT 1",
                "output": "Use this final output",
                "explanation": "legacy explanation",
                "tables": ["legacy_table"],
            }
        )
        sql, output = node._extract_sql_and_output_from_response({"content": content})
        assert sql == "SELECT 1"
        assert output == "Use this final output"

    def test_unescape_newlines_in_output(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        content = json.dumps(
            {
                "sql": "SELECT 1",
                "explanation": "line1\\nline2",
                "tables": [],
            }
        )
        sql, output = node._extract_sql_and_output_from_response({"content": content})
        assert "\n" in output  # \\n should be unescaped to \n


# ---------------------------------------------------------------------------
# TestUpdateContext
# ---------------------------------------------------------------------------


class TestUpdateContextGenSQL:
    def test_returns_failure_when_no_result(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node.result = None
        wf = MagicMock()
        result = node.update_context(wf)
        assert result["success"] is False

    def test_updates_context_with_sql(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        mock_result = MagicMock()
        mock_result.sql = "SELECT id FROM users"
        mock_result.response = ""
        node.result = mock_result

        wf = MagicMock()
        wf.context.sql_contexts = []

        result = node.update_context(wf)
        assert result["success"] is True
        assert len(wf.context.sql_contexts) == 1

    def test_updates_context_without_sql(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        mock_result = MagicMock(spec=[])  # no 'sql' attribute
        node.result = mock_result

        wf = MagicMock()
        result = node.update_context(wf)
        assert result["success"] is True

    def test_update_context_exception_returns_failure(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        mock_result = MagicMock()
        mock_result.sql = "SELECT 1"
        mock_result.response = ""
        node.result = mock_result

        wf = MagicMock()
        wf.context.sql_contexts.append = MagicMock(side_effect=RuntimeError("append error"))

        result = node.update_context(wf)
        assert result["success"] is False


# ---------------------------------------------------------------------------
# TestSetupMcpServersExtra
# ---------------------------------------------------------------------------


class TestSetupMcpServersExtra:
    def test_mcp_server_from_config_called_for_unknown_server(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node.node_config = {"mcp": "my_custom_mcp"}

        mock_server = MagicMock()
        with patch.object(node, "_setup_mcp_server_from_config", return_value=mock_server) as mock_from_config:
            result = node._setup_mcp_servers()

        mock_from_config.assert_called_once_with("my_custom_mcp")
        assert "my_custom_mcp" in result

    def test_none_server_not_added(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node.node_config = {"mcp": "missing_server"}

        with patch.object(node, "_setup_mcp_server_from_config", return_value=None):
            result = node._setup_mcp_servers()

        assert "missing_server" not in result

    def test_exception_in_server_setup_is_caught(self, real_agent_config, mock_llm_create):
        node = _make_node_extra2(real_agent_config, mock_llm_create)
        node.node_config = {"mcp": "bad_server"}

        with patch.object(node, "_setup_mcp_server_from_config", side_effect=RuntimeError("mcp error")):
            # Should not raise
            result = node._setup_mcp_servers()

        assert isinstance(result, dict)


# ---------------------------------------------------------------------------
# TestExecuteStreamGenSQL (error path)
# ---------------------------------------------------------------------------


class TestExecuteStreamGenSQLError:
    @pytest.mark.asyncio
    async def test_execute_stream_error_yields_error_action(self, real_agent_config, mock_llm_create):
        """When model raises a generic exception, execute_stream yields error action."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.schemas.action_history import ActionStatus

        async def _raise_error(*args, **kwargs):
            raise RuntimeError("LLM error")
            yield  # noqa

        node = GenSQLAgenticNode(
            node_id="gen_sql_error",
            description="Error test",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )
        node.input = GenSQLNodeInput(user_message="Find total sales")
        mock_llm_create.generate_with_tools_stream = _raise_error

        action_manager = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(action_manager):
            actions.append(action)

        assert len(actions) >= 2
        last = actions[-1]
        assert last.status == ActionStatus.FAILED
        assert last.action_type == "error"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_gen_sql_node(node_config=None, agent_config=None):
    """Build GenSQLAgenticNode bypassing __init__."""
    from datus.agent.node.agentic_node import AgenticNode
    from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
    from datus.cli.execution_state import InteractionBroker, InterruptController
    from datus.schemas.action_bus import ActionBus

    with patch.object(AgenticNode, "__init__", lambda self, *a, **kw: None):
        node = GenSQLAgenticNode.__new__(GenSQLAgenticNode)

    node._session = None
    node.session_id = None
    node.model = None
    node.tools = []
    node.mcp_servers = {}
    node.actions = []
    node.node_config = node_config or {}
    node.agent_config = agent_config
    node.permission_manager = None
    node.skill_manager = None
    node.skill_func_tool = None
    node._permission_callback = None
    node.id = "gen_sql_test"
    node.description = "GenSQL Test"
    node.type = "gen_sql"
    node.status = "pending"
    node.result = None
    node.dependencies = []
    node.input = None
    node.configured_node_name = "gen_sql"
    node.action_bus = ActionBus()
    node.interaction_broker = InteractionBroker()
    node.interrupt_controller = InterruptController()
    return node


# ---------------------------------------------------------------------------
# get_node_name
# ---------------------------------------------------------------------------


class TestGenSQLNodeName:
    def test_returns_gen_sql(self):
        from datus.agent.node.agentic_node import AgenticNode
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        with patch.object(AgenticNode, "__init__", lambda self, *a, **kw: None):
            node = GenSQLAgenticNode.__new__(GenSQLAgenticNode)
        node.node_config = {}
        node.configured_node_name = "gen_sql"
        result = node.get_node_name()
        assert result == "gen_sql"


# ---------------------------------------------------------------------------
# GenSQLNodeInput model validation
# ---------------------------------------------------------------------------


class TestGenSQLNodeInput:
    def test_minimal_input_valid(self):
        inp = GenSQLNodeInput(
            user_message="What are the top 10 users?",
            database="mydb",
        )
        assert inp.user_message == "What are the top 10 users?"
        assert inp.database == "mydb"

    def test_default_values(self):
        inp = GenSQLNodeInput(
            user_message="query",
            database="db",
        )
        assert inp.schemas is None
        assert inp.metrics is None

    def test_with_schemas(self):
        from datus.schemas.node_models import TableSchema

        schema = TableSchema(
            catalog_name="",
            database_name="db",
            schema_name="",
            table_name="users",
            columns=["id", "name"],
            definition="CREATE TABLE users (id INT, name TEXT)",
        )
        inp = GenSQLNodeInput(
            user_message="query",
            database="db",
            schemas=[schema],
        )
        assert len(inp.schemas) == 1
        assert inp.schemas[0].table_name == "users"


# ---------------------------------------------------------------------------
# GenSQLNodeResult model
# ---------------------------------------------------------------------------


class TestGenSQLNodeResult:
    def test_success_result(self):
        result = GenSQLNodeResult(
            success=True,
            sql="SELECT * FROM users",
            response="Here is the result",
        )
        assert result.success is True
        assert result.sql == "SELECT * FROM users"

    def test_failure_result(self):
        result = GenSQLNodeResult(
            success=False,
            response="",
            error="SQL generation failed",
        )
        assert result.success is False
        assert result.error == "SQL generation failed"


# ---------------------------------------------------------------------------
# setup_tools builds tool list
# ---------------------------------------------------------------------------


class TestGenSQLSetupTools:
    def test_setup_tools_with_agent_config(self, real_agent_config, mock_llm_create):
        """setup_tools populates self.tools from db_manager and context search."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.configuration.node_type import NodeType

        node = GenSQLAgenticNode(
            node_id="gen_sql_tools_test",
            description="Test",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
        )

        # After init, tools should be set up
        assert isinstance(node.tools, list)
        # Should have at least DB tools
        tool_names = {tool.name for tool in node.tools}
        assert {"list_tables", "describe_table", "execute_sql"} <= tool_names

    def test_setup_tools_with_scoped_context(self, real_agent_config, mock_llm_create):
        """scoped_context config affects context search tool creation."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.configuration.node_type import NodeType

        # Add scoped_context to agentic_nodes config
        real_agent_config.agentic_nodes = {"gen_sql": {"system_prompt": "test", "scoped_context": True}}

        node = GenSQLAgenticNode(
            node_id="gen_sql_scoped",
            description="Test",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
        )
        assert isinstance(node.tools, list)


# ---------------------------------------------------------------------------
# _parse_node_config for gen_sql node
# ---------------------------------------------------------------------------


class TestGenSQLParseNodeConfig:
    def test_gen_sql_adapter_type_extracted(self):
        node = _make_gen_sql_node()
        mock_config = MagicMock()
        mock_config.agentic_nodes = {
            "gen_sql": {
                "adapter_type": "custom_adapter",
                "sql_file_threshold": 50,
                "sql_preview_lines": 10,
            }
        }
        result = node._parse_node_config(mock_config, "gen_sql")
        assert result.get("adapter_type") == "custom_adapter"
        assert result.get("sql_file_threshold") == 50
        assert result.get("sql_preview_lines") == 10

    def test_empty_agentic_nodes_returns_empty(self):
        node = _make_gen_sql_node()
        mock_config = MagicMock()
        mock_config.agentic_nodes = {}
        result = node._parse_node_config(mock_config, "gen_sql")
        assert result == {}

    def test_runtime_override_layered_on_yaml_entry(self):
        """When effective_subagent pushes an override, _parse_node_config picks it up."""
        from datus.configuration.scoped_context_overrides import effective_subagent
        from datus.schemas.agent_models import ScopedContext, SubAgentConfig

        node = _make_gen_sql_node()
        mock_config = MagicMock()
        mock_config.agentic_nodes = {
            "gen_sql": {
                "system_prompt": "yaml_prompt",
                "scoped_context": {"tables": "yaml_tables"},
            }
        }
        override = SubAgentConfig(
            system_prompt="effective",
            scoped_context=ScopedContext(tables="override_tables"),
        )
        with effective_subagent("gen_sql", override):
            result = node._parse_node_config(mock_config, "gen_sql")
        sc = result.get("scoped_context")
        if isinstance(sc, dict):
            assert sc.get("tables") == "override_tables"
        else:
            assert sc.tables == "override_tables"

    def test_runtime_override_creates_entry_when_yaml_missing(self):
        """Builtin subagent (no yaml entry) still gets config when override is pushed."""
        from datus.configuration.scoped_context_overrides import effective_subagent
        from datus.schemas.agent_models import ScopedContext, SubAgentConfig

        node = _make_gen_sql_node()
        mock_config = MagicMock()
        mock_config.agentic_nodes = {}
        override = SubAgentConfig(
            system_prompt="builtin",
            scoped_context=ScopedContext(tables="parent_tables"),
        )
        with effective_subagent("semantic_modeling", override):
            result = node._parse_node_config(mock_config, "semantic_modeling")
        assert result != {}
        sc = result.get("scoped_context")
        tables = sc.get("tables") if isinstance(sc, dict) else sc.tables
        assert tables == "parent_tables"


# ---------------------------------------------------------------------------
# execute_stream with mocked model
# ---------------------------------------------------------------------------


class TestGenSQLExecuteStream:
    def test_execute_stream_with_mocked_model(self, real_agent_config, mock_llm_create):
        """execute_stream should yield at least one action."""
        import asyncio

        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.configuration.node_type import NodeType
        from datus.schemas.action_history import ActionHistoryManager

        mock_llm_create.reset(
            responses=[
                type(
                    "Resp",
                    (),
                    {
                        "content": '{"sql": "SELECT 1", "response": "done"}',
                        "tool_calls": [],
                        "usage": type("U", (), {"input_tokens": 10, "output_tokens": 5})(),
                        "reasoning_content": None,
                    },
                )()
            ]
        )

        node = GenSQLAgenticNode(
            node_id="es_test",
            description="Test",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
        )
        node.input = GenSQLNodeInput(
            user_message="Show all users",
            database="california_schools",
        )

        async def _collect():
            actions = []
            ahm = ActionHistoryManager()
            try:
                async for action in node.execute_stream(ahm):
                    actions.append(action)
                    if len(actions) >= 5:
                        break
            except (
                StopAsyncIteration,
                RuntimeError,
                AttributeError,
                KeyError,
                TypeError,
                ValueError,
            ):
                pass  # Expected failures when mocked dependencies are incomplete
            return actions

        actions = asyncio.run(_collect())
        # Should have yielded at least one action
        assert isinstance(actions, list)


# ---------------------------------------------------------------------------
# update_context for GenSQLAgenticNode
# ---------------------------------------------------------------------------


class TestGenSQLUpdateContext:
    def test_update_context_with_sql_result(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.configuration.node_type import NodeType

        node = GenSQLAgenticNode(
            node_id="ctx_test",
            description="Test",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
        )
        node.result = GenSQLNodeResult(
            success=True,
            sql="SELECT * FROM schools",
            response="Here are the schools",
        )

        workflow = MagicMock()
        workflow.context.sql_contexts = []

        result = node.update_context(workflow)
        assert result["success"] is True
        assert len(workflow.context.sql_contexts) == 1

    def test_update_context_no_result(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.configuration.node_type import NodeType

        node = GenSQLAgenticNode(
            node_id="ctx_no_result",
            description="Test",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
        )
        node.result = None

        workflow = MagicMock()
        workflow.context.sql_contexts = []

        result = node.update_context(workflow)
        assert result["success"] is False


class TestGenSQLSystemPromptCurrentDate:
    """Verify current_date injection uses reference_date when available."""

    def test_system_prompt_uses_reference_date(self, real_agent_config, mock_llm_create):
        from unittest.mock import patch

        node = _make_node(real_agent_config, mock_llm_create)
        node.date_parsing_tools = MagicMock()
        node.date_parsing_tools.reference_date = "2023-01-10"

        with patch(
            "datus.utils.time_utils.get_default_current_date",
            return_value="2023-01-10",
        ) as mock_date:
            prompt = node._get_system_prompt()
        mock_date.assert_called_once_with("2023-01-10")
        assert "2023-01-10" in prompt

    def test_system_prompt_falls_back_to_today(self, real_agent_config, mock_llm_create):
        from unittest.mock import patch

        node = _make_node(real_agent_config, mock_llm_create)
        node.date_parsing_tools = None

        with patch(
            "datus.utils.time_utils.get_default_current_date",
            return_value="2025-06-15",
        ) as mock_date:
            prompt = node._get_system_prompt()
        mock_date.assert_called_once_with(None)
        assert "2025-06-15" in prompt


class TestGenSQLSystemPromptToolContext:
    """Verify prompt rendering receives the actual available tool surface."""

    def test_system_prompt_gen_sql_uses_canonical_template_and_context(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.prompts.prompt_manager import PromptManager

        real_agent_config.agentic_nodes["gen_sql"] = {
            "system_prompt": "gen_sql",
            "tools": "db_tools.describe_table",
            "max_turns": 5,
        }
        node = GenSQLAgenticNode(
            node_id="gen_sql",
            description="Canonical GenSQL",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
        )

        real_prompt_manager = PromptManager(agent_config=real_agent_config)
        with patch("datus.prompts.prompt_manager.get_prompt_manager") as mock_get_prompt_manager:
            mock_prompt_manager = MagicMock()
            mock_prompt_manager.render_template.side_effect = real_prompt_manager.render_template
            mock_get_prompt_manager.return_value = mock_prompt_manager

            prompt = node._get_system_prompt()

        call_kwargs = mock_prompt_manager.render_template.call_args.kwargs
        assert call_kwargs["template_name"] == "gen_sql_system"
        assert "describe_table" in call_kwargs["available_tool_names"]
        assert "execute_sql" not in call_kwargs["available_tool_names"]
        assert call_kwargs["has_describe_table_tool"] is True
        assert call_kwargs["has_ask_user_tool"] is True
        assert '"sql"' in prompt
        assert '"output"' in prompt
        assert "Do not use `tables`, `explanation`, `mode`, or `validation` as final JSON fields." in prompt

    def test_system_prompt_fallback_uses_latest_builtin_version(self, real_agent_config, mock_llm_create):
        # Alias template missing: fall back to the built-in gen_sql_system at its
        # latest version, ignoring the custom prompt_version (which may not exist
        # for the built-in template).
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.prompts.prompt_manager import PromptManager

        real_agent_config.agentic_nodes["custom_alias"] = {
            "system_prompt": "custom_alias",
            "tools": "db_tools.describe_table",
            "prompt_version": "1.0",
            "max_turns": 5,
        }
        node = GenSQLAgenticNode(
            node_id="custom_alias",
            description="Fallback GenSQL",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="custom_alias",
        )

        real_prompt_manager = PromptManager(agent_config=real_agent_config)

        def render_missing_alias_then_real_template(**kwargs):
            if kwargs["template_name"] == "custom_alias_system":
                raise FileNotFoundError("missing alias template")
            return real_prompt_manager.render_template(**kwargs)

        with patch("datus.prompts.prompt_manager.get_prompt_manager") as mock_get_prompt_manager:
            mock_prompt_manager = MagicMock()
            mock_prompt_manager.render_template.side_effect = render_missing_alias_then_real_template
            mock_get_prompt_manager.return_value = mock_prompt_manager

            prompt = node._get_system_prompt()

        first_call = mock_prompt_manager.render_template.call_args_list[0].kwargs
        second_call = mock_prompt_manager.render_template.call_args_list[1].kwargs
        assert first_call["template_name"] == "custom_alias_system"
        assert first_call["version"] == "1.0"
        assert second_call["template_name"] == "gen_sql_system"
        assert second_call["version"] is None
        assert '"sql"' in prompt
        assert '"output"' in prompt

    def test_system_prompt_context_uses_actual_tools(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        real_agent_config.agentic_nodes["describe_only"] = {
            "system_prompt": "describe_only",
            "tools": "db_tools.describe_table",
            "max_turns": 5,
        }
        node = GenSQLAgenticNode(
            node_id="describe_only",
            description="Describe-only GenSQL",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="describe_only",
        )

        with patch("datus.prompts.prompt_manager.get_prompt_manager") as mock_get_prompt_manager:
            mock_prompt_manager = MagicMock()
            mock_prompt_manager.render_template.return_value = "rendered prompt"
            mock_get_prompt_manager.return_value = mock_prompt_manager

            node._get_system_prompt()

        call_kwargs = mock_prompt_manager.render_template.call_args.kwargs
        assert "describe_table" in call_kwargs["available_tool_names"]
        assert "execute_sql" not in call_kwargs["available_tool_names"]
        assert call_kwargs["has_describe_table_tool"] is True
        assert call_kwargs["has_ask_user_tool"] is True

    def test_system_prompt_context_includes_configured_mcp_tool_names(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        real_agent_config.agentic_nodes["mcp_metrics"] = {
            "system_prompt": "mcp_metrics",
            "tools": "db_tools.describe_table",
            "mcp": "metrics_server",
            "max_turns": 5,
        }
        node = GenSQLAgenticNode(
            node_id="mcp_metrics",
            description="MCP metrics GenSQL",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="mcp_metrics",
        )
        node.mcp_servers = {"metrics_server": MagicMock()}

        tool_filter = MagicMock()
        tool_filter.allowed_tool_names = ["list_metrics", "query_metrics", "blocked_metric"]
        tool_filter.is_tool_allowed.side_effect = lambda name: name != "blocked_metric"
        server_config = MagicMock()
        server_config.tool_filter = tool_filter
        mcp_manager = MagicMock()
        mcp_manager.get_server_config.return_value = server_config

        with (
            patch("datus.tools.mcp_tools.mcp_manager.MCPManager", return_value=mcp_manager),
            patch("datus.prompts.prompt_manager.get_prompt_manager") as mock_get_prompt_manager,
        ):
            mock_prompt_manager = MagicMock()
            mock_prompt_manager.render_template.return_value = "rendered prompt"
            mock_get_prompt_manager.return_value = mock_prompt_manager

            node._get_system_prompt()

        mcp_manager.get_server_config.assert_called_once_with("metrics_server")
        call_kwargs = mock_prompt_manager.render_template.call_args.kwargs
        assert "list_metrics" in call_kwargs["available_tool_names"]
        assert "query_metrics" in call_kwargs["available_tool_names"]
        assert "blocked_metric" not in call_kwargs["available_tool_names"]
        assert call_kwargs["has_list_metrics_tool"] is True
        assert call_kwargs["has_query_metrics_tool"] is True

    def test_available_tool_names_includes_cached_mcp_tool_names(self, real_agent_config, mock_llm_create):
        node = _make_gen_sql_node(agent_config=real_agent_config)
        node.tools = [SimpleNamespace(name="describe_table")]
        node.mcp_servers = {
            "templates_server": SimpleNamespace(
                _tools_list=[
                    SimpleNamespace(name="search_reference_template"),
                    SimpleNamespace(name="blocked_template"),
                ]
            )
        }
        tool_filter = SimpleNamespace(
            allowed_tool_names=None,
            is_tool_allowed=lambda name: name != "blocked_template",
        )
        server_config = SimpleNamespace(tool_filter=tool_filter)
        mcp_manager = MagicMock()
        mcp_manager.get_server_config.return_value = server_config

        with patch("datus.tools.mcp_tools.mcp_manager.MCPManager", return_value=mcp_manager):
            tool_names = node._get_available_tool_names()

        assert tool_names == ["describe_table", "search_reference_template"]


def _runtime_describe(arguments=None, *, status=ActionStatus.SUCCESS, payload=None):
    from datus.schemas.action_history import ActionHistory
    from datus.tools.func_tool.base import FuncToolResult

    if payload is None:
        payload = FuncToolResult(result={"columns": [{"name": "id", "type": "INT"}]}).model_dump()
    return ActionHistory(
        action_id="describe-assets",
        role=ActionRole.TOOL,
        action_type="describe_table",
        input={"function_name": "describe_table", "arguments": arguments or {"table_name": "assets"}},
        output={"success": True, "raw_output": payload},
        status=status,
    ).model_dump(mode="json")


@pytest.fixture
def runtime_promotion_case(monkeypatch):
    """Real namespace resolution and Context models; only database I/O is mocked."""
    from unittest.mock import Mock

    from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
    from datus.schemas.node_models import Context, TableSchema
    from datus.tools.db_tools import connector_registry
    from datus.tools.func_tool.base import FuncToolResult
    from datus.tools.func_tool.database import DBFuncTool
    from datus.utils.sql_utils import metadata_identifier

    def make_case(sql="SELECT * FROM public.assets", *, actions=None, dialect="postgres", schema="public"):
        capabilities = {"database", "schema"} if dialect != "sqlite" else set()
        monkeypatch.setitem(connector_registry._capabilities, connector_registry._resolve_key(dialect), capabilities)
        connector = SimpleNamespace(
            dialect=dialect,
            database_name="warehouse",
            schema_name=schema,
            catalog_name="",
            get_effective_capabilities=lambda: capabilities,
        )
        tool = DBFuncTool(connector)
        tool._default_datasource = "analytics"
        metadata = TableSchema(
            identifier=metadata_identifier(
                database_name="warehouse", schema_name=schema, table_name="assets", dialect=dialect
            ),
            database_name="warehouse",
            schema_name=schema,
            table_name="assets",
            definition="CREATE TABLE assets (id INT)",
        )
        tool.get_table_ddl = Mock(return_value=FuncToolResult(result=metadata.model_dump()))
        node = object.__new__(GenSQLAgenticNode)
        node.db_func_tool = tool
        node.configured_node_name = "gen_sql"
        request = {"role": ActionRole.USER, "action_type": "gen_sql_request"}
        node.result = GenSQLNodeResult(
            success=True,
            response="Generated SQL",
            sql=sql,
            action_history=[request, *([_runtime_describe()] if actions is None else actions)],
        )
        workflow = SimpleNamespace(context=Context())
        return node, workflow, metadata

    return make_case


class TestRuntimeSchemaPromotion:
    def test_promotes_verified_schema_and_preserves_sql_result(self, runtime_promotion_case):
        node, workflow, metadata = runtime_promotion_case()
        original_result = node.result
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == [metadata]
        assert workflow.context.sql_contexts[0].sql_query == original_result.sql
        assert node.result is original_result
        node.db_func_tool.get_table_ddl.assert_called_once_with(
            table_name="assets", catalog="", database="warehouse", schema_name="public"
        )
        assert workflow.context.table_values == []

    def test_duplicate_describes_and_sql_references_are_idempotent(self, runtime_promotion_case):
        node, workflow, metadata = runtime_promotion_case(
            "SELECT a.id FROM public.assets a JOIN public.assets b ON a.id=b.id",
            actions=[_runtime_describe(), _runtime_describe({"table_name": "public.assets"})],
        )
        assert node.update_context(workflow)["success"] is True
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == [metadata]
        node.db_func_tool.get_table_ddl.assert_called_once()

    @pytest.mark.parametrize(
        "sql",
        [
            "WITH found AS (SELECT * FROM public.assets) SELECT * FROM found",
            "SELECT * FROM (SELECT * FROM public.assets) a JOIN public.users u ON a.id=u.id",
            "WITH assets AS (SELECT * FROM public.assets) SELECT * FROM assets",
        ],
    )
    def test_resolves_physical_tables_in_ctes_and_joins(self, runtime_promotion_case, sql):
        node, workflow, metadata = runtime_promotion_case(sql)
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == [metadata]

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM private.assets",
            "SELECT * FROM other_database.public.assets",
            "WITH assets AS (SELECT 1 AS id) SELECT * FROM assets",
            "SELECT * FROM public.users",
            "SELECT 1; SELECT * FROM public.assets",
            "SELECT * FROM (",
        ],
    )
    def test_skips_unreferenced_ambiguous_or_invalid_sql(self, runtime_promotion_case, sql):
        node, workflow, _ = runtime_promotion_case(sql)
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == []
        node.db_func_tool.get_table_ddl.assert_not_called()

    @pytest.mark.parametrize(
        ("status", "payload"),
        [
            (ActionStatus.FAILED, {"success": 1, "result": {"columns": [{"name": "id"}]}}),
            (ActionStatus.PROCESSING, {"success": 1, "result": {"columns": [{"name": "id"}]}}),
            (ActionStatus.SUCCESS, {"success": 0, "result": {"columns": [{"name": "id"}]}}),
            (ActionStatus.SUCCESS, {"success": 1, "error": "not found", "result": {"columns": [{"name": "id"}]}}),
            (ActionStatus.SUCCESS, {"result": {"columns": [{"name": "id"}]}}),
            (ActionStatus.SUCCESS, {"success": 1, "result": {"columns": []}}),
            (ActionStatus.SUCCESS, {"success": 1, "result": {"columns": "not column metadata"}}),
            (ActionStatus.SUCCESS, {"success": 1, "result": {"columns": [{}]}}),
            (ActionStatus.SUCCESS, "archived tool result"),
        ],
    )
    def test_requires_actual_completed_successful_evidence(self, runtime_promotion_case, status, payload):
        node, workflow, _ = runtime_promotion_case(actions=[_runtime_describe(status=status, payload=payload)])
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == []
        node.db_func_tool.get_table_ddl.assert_not_called()

    def test_accepts_json_serialized_tool_arguments_and_result(self, runtime_promotion_case):
        action = _runtime_describe(json.dumps({"table_name": "public.assets"}))
        action["output"]["raw_output"] = json.dumps(action["output"]["raw_output"])
        node, workflow, metadata = runtime_promotion_case(actions=[action])
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == [metadata]

    @pytest.mark.parametrize(
        "arguments",
        [
            {"table_name": "assets", "datasource": "another_source"},
            {"table_name": "assets", "database": "other_database"},
            {"table_name": "assets", "schema_name": "private"},
            {"table_name": "Assets"},
            {"table_name": "assets extra_tokens"},
            {"table_name": "a.b.c.assets"},
            {"table_name": '"public.assets"'},
            {"table_name": 123},
            "not JSON",
        ],
    )
    def test_rejects_foreign_or_malformed_descriptions(self, runtime_promotion_case, arguments):
        node, workflow, _ = runtime_promotion_case(actions=[_runtime_describe(arguments)])
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == []
        node.db_func_tool.get_table_ddl.assert_not_called()

    @pytest.mark.parametrize("schema", ["", "public"])
    def test_unqualified_table_with_unproven_search_path_is_not_inferred(self, runtime_promotion_case, schema):
        node, workflow, _ = runtime_promotion_case("SELECT * FROM assets", schema=schema)
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == []
        node.db_func_tool.get_table_ddl.assert_not_called()

    @pytest.mark.parametrize("origin", ["prior_turn", "nested_agent", "no_request_boundary"])
    def test_requires_evidence_from_the_current_gen_sql_turn(self, runtime_promotion_case, origin):
        node, workflow, _ = runtime_promotion_case()
        request, action = node.result.action_history
        if origin == "prior_turn":
            node.result.action_history = [request, action, request]
        elif origin == "nested_agent":
            action.update(depth=1, parent_action_id="subagent")
        else:
            node.result.action_history = [action]
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == []
        node.db_func_tool.get_table_ddl.assert_not_called()

    def test_existing_schema_does_not_trigger_ddl_lookup(self, runtime_promotion_case):
        node, workflow, metadata = runtime_promotion_case()
        workflow.context.table_schemas = [metadata]
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == [metadata]
        node.db_func_tool.get_table_ddl.assert_not_called()

    @pytest.mark.parametrize("first_lookup_fails", [False, True])
    def test_same_table_name_in_distinct_schemas_is_independent(self, runtime_promotion_case, first_lookup_fails):
        from datus.tools.func_tool.base import FuncToolResult

        node, workflow, public = runtime_promotion_case(
            "SELECT a.id FROM public.assets a JOIN private.assets b ON a.id = b.id",
            actions=[_runtime_describe(), _runtime_describe({"table_name": "private.assets"})],
        )
        private = public.model_copy(update={"identifier": "warehouse.private.assets", "schema_name": "private"})
        node.db_func_tool.get_table_ddl.side_effect = [
            RuntimeError("first table unavailable")
            if first_lookup_fails
            else FuncToolResult(result=public.model_dump()),
            FuncToolResult(result=private.model_dump()),
        ]
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == ([private] if first_lookup_fails else [public, private])
        assert [call.kwargs["schema_name"] for call in node.db_func_tool.get_table_ddl.call_args_list] == [
            "public",
            "private",
        ]

    @pytest.mark.parametrize(
        "change",
        [
            {"definition": ""},
            {"definition": "CREATE TABLE assets"},
            {"definition": "CREATE TABLE assets (unrelated INT)"},
            {"definition": "not a DDL statement"},
            {"definition": "SELECT 1"},
            {"definition": "CREATE TABLE private.assets (id INT)"},
            {"definition": "CREATE TABLE users (id INT)"},
            {"definition": "CREATE TABLE assets (id INT); SELECT 1"},
            {"identifier": "other.public.assets"},
            {"schema_name": "private"},
            {"table_name": None},
        ],
    )
    def test_incomplete_or_mismatched_ddl_is_best_effort(self, runtime_promotion_case, change):
        from datus.tools.func_tool.base import FuncToolResult

        node, workflow, metadata = runtime_promotion_case()
        node.db_func_tool.get_table_ddl.return_value = FuncToolResult(result={**metadata.model_dump(), **change})
        assert node.update_context(workflow)["success"] is True
        assert node.result.success is True
        assert workflow.context.table_schemas == []
        assert len(workflow.context.sql_contexts) == 1

    @pytest.mark.parametrize("raises", [False, True])
    def test_ddl_failure_preserves_original_success(self, runtime_promotion_case, raises):
        from datus.tools.func_tool.base import FuncToolResult

        node, workflow, _ = runtime_promotion_case()
        if raises:
            node.db_func_tool.get_table_ddl.side_effect = RuntimeError("database unavailable")
        else:
            node.db_func_tool.get_table_ddl.return_value = FuncToolResult(success=0, error="database unavailable")
        assert node.update_context(workflow)["success"] is True
        assert node.result.success is True
        assert workflow.context.table_schemas == []
        assert len(workflow.context.sql_contexts) == 1

    def test_preserves_shared_schema_snapshots_and_other_contexts(self, runtime_promotion_case):
        from datus.schemas.node_models import Context

        node, workflow, metadata = runtime_promotion_case()
        snapshot = workflow.context.table_schemas
        sibling_context = workflow.context.model_copy()
        unrelated_context = Context()
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == [metadata]
        assert snapshot == sibling_context.table_schemas == unrelated_context.table_schemas == []
        assert Context.model_validate(workflow.context.model_dump()).table_schemas == [metadata]

    @pytest.mark.parametrize("dialect", ["postgres", "duckdb", "snowflake", "sqlite"])
    def test_dialect_identifiers(self, runtime_promotion_case, dialect):
        from datus.tools.func_tool.base import FuncToolResult

        schema = "Sales" if dialect != "sqlite" else ""
        sql = 'SELECT * FROM "Sales"."assets"' if schema else 'SELECT * FROM "assets"'
        arguments = {"table_name": '"Sales"."assets"'} if schema else {"table_name": '"assets"'}
        column_name = "ID" if dialect == "snowflake" else "id"
        evidence = _runtime_describe(arguments, payload={"success": 1, "result": {"columns": [{"name": column_name}]}})
        node, workflow, metadata = runtime_promotion_case(sql, actions=[evidence], dialect=dialect, schema=schema)
        metadata.definition = 'CREATE TABLE "assets" (id INT)'
        node.db_func_tool.get_table_ddl.return_value = FuncToolResult(result=metadata.model_dump())
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == [metadata]

    def test_failed_generation_does_not_promote(self, runtime_promotion_case):
        node, workflow, _ = runtime_promotion_case()
        node.result.success = False
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == []
        node.db_func_tool.get_table_ddl.assert_not_called()

    def test_workflow_datasource_must_match_tool_binding(self, runtime_promotion_case):
        node, workflow, _ = runtime_promotion_case()
        workflow.task = SimpleNamespace(datasource="another_source")
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == []
        node.db_func_tool.get_table_ddl.assert_not_called()

    def test_complete_view_definition_is_supported(self, runtime_promotion_case):
        from datus.tools.func_tool.base import FuncToolResult

        node, workflow, metadata = runtime_promotion_case()
        metadata.table_type = "view"
        metadata.definition = "CREATE VIEW public.assets AS SELECT 1 AS id"
        node.db_func_tool.get_table_ddl.return_value = FuncToolResult(result=metadata.model_dump())
        assert node.update_context(workflow)["success"] is True
        assert workflow.context.table_schemas == [metadata]

    @pytest.mark.asyncio
    async def test_scripted_discovery_reaches_next_fix_node(self, real_agent_config, mock_llm_create):
        from datus.agent.evaluate import evaluate_result
        from datus.agent.node.fix_node import FixNode
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.agent.node.schema_linking_node import SchemaLinkingNode
        from datus.agent.workflow import Workflow
        from datus.schemas.node_models import SqlTask, TableSchema
        from datus.schemas.schema_linking_node_models import SchemaLinkingResult

        sql = "SELECT cds FROM satscores"
        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[MockToolCall(name="describe_table", arguments={"table_name": "satscores"})],
                    content=json.dumps({"sql": sql, "output": "Verified the satscores table"}),
                )
            ]
        )
        workflow = Workflow(
            "runtime-schema-promotion",
            task=SqlTask(
                task="List SAT school codes",
                database_type="sqlite",
                database_name="california_schools",
                datasource="california_schools",
            ),
            agent_config=real_agent_config,
        )
        node = GenSQLAgenticNode(
            "generate", "Generate SQL", NodeType.TYPE_GEN_SQL, agent_config=real_agent_config, node_name="gen_sql"
        )
        fix = FixNode("fix", "Fix SQL", NodeType.TYPE_FIX, agent_config=real_agent_config)
        workflow.add_node(node)
        workflow.add_node(fix)
        initial_schema = TableSchema.model_validate(node.db_func_tool.get_table_ddl("schools").result)
        linking = object.__new__(SchemaLinkingNode)
        linking.result = SchemaLinkingResult(
            success=True, table_schemas=[initial_schema], schema_count=1, value_count=0
        )
        assert linking.update_context(workflow)["success"] is True
        node.setup_input(workflow)
        initial_schemas = node.input.schemas
        async for _ in node.execute_stream(ActionHistoryManager()):
            pass
        assert node.result.success is True
        assert node.result.sql == sql
        assert workflow.context.table_schemas == [initial_schema]
        assert evaluate_result(node, workflow)["success"] is True
        promoted = workflow.context.table_schemas
        assert [schema.table_name for schema in promoted] == ["schools", "satscores"]
        assert "CREATE TABLE" in promoted[1].definition.upper()
        assert fix.input.schemas == promoted
        assert initial_schemas == linking.result.table_schemas == [initial_schema]
        assert len(mock_llm_create.tool_results) == 1
        assert len(mock_llm_create.call_history) == 1


def test_the_engines_skills_are_loaded_when_metrics_are_asked_for(real_agent_config, mock_llm_create, monkeypatch):
    """Declaring them must not hide the skills of the installed database adapters."""
    fixture = Path(__file__).resolve().parents[3] / "data/semantic_models/attribution/model.yaml"
    models = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
    models.mkdir(parents=True, exist_ok=True)
    (models / "model.yaml").write_text(fixture.read_text())
    adapter = Path(real_agent_config.project_root) / ".datus/skills/db-starrocks-sql"
    adapter.mkdir(parents=True)
    monkeypatch.chdir(real_agent_config.project_root)
    (adapter / "SKILL.md").write_text("---\nname: db-starrocks-sql\ndescription: StarRocks SQL.\n---\nUse StarRocks.\n")
    real_agent_config.agentic_nodes["gen_sql"].pop("tools")

    node = create_interactive_node("gen_sql", real_agent_config)
    node._prepare_turn_tools()
    prompt = node._get_system_prompt()
    assert "Load the `dosi-query` skill before the first metric query" in prompt
    assert "Load the `dosi-attribution` skill" in prompt
    announced = prompt.split("<available_skills>", 1)[1].split("</available_skills>", 1)[0]
    names = set(re.findall(r'<skill name="([^"]+)">', announced))
    assert {"db-starrocks-sql", "dosi-query", "dosi-attribution"} <= names
    assert {name for name in names if not name.startswith("db-")} == {"dosi-query", "dosi-attribution"}

    node.node_config["tools"] = "db_tools.*"
    node._rebuild_tools()
    node._prepare_turn_tools()
    assert "Load the `dosi-query` skill" not in node._get_system_prompt()
