# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Unit tests for CompareAgenticNode.

NO MOCK except LLM: uses real AgentConfig, real SQLite database, real tools,
real PathManager, real prompt templates. Only LLMBaseModel.create_model is mocked
via the conftest mock_llm_create fixture.
"""

import json

import pytest

from datus.schemas.action_history import ActionRole, ActionStatus
from datus.schemas.compare_node_models import CompareInput
from datus.schemas.node_models import SQLContext, SqlTask
from tests.unit_tests.mock_llm_model import (
    MockToolCall,
    build_simple_response,
    build_tool_then_response,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_compare_input():
    """Create a standard CompareInput for testing."""
    sql_task = SqlTask(
        database_type="sqlite",
        database_name="california_schools",
        task="Find average SAT reading score",
    )
    sql_context = SQLContext(
        sql_query="SELECT AVG(AvgScrRead) FROM satscores",
        explanation="Aggregate average SAT reading score across all schools",
        sql_return="AvgScrRead\n479.699",
        sql_error="",
    )
    return CompareInput(
        sql_task=sql_task,
        sql_context=sql_context,
        expectation="Expected: average SAT reading score from the satscores table",
    )


def _create_compare_node(real_agent_config, **kwargs):
    """Create a CompareAgenticNode with real config and real dependencies."""
    from datus.agent.node.compare_agentic_node import CompareAgenticNode

    defaults = dict(
        node_name="compare",
        agent_config=real_agent_config,
    )
    defaults.update(kwargs)
    return CompareAgenticNode(**defaults)


# ===========================================================================
# Test Initialization
# ===========================================================================


class TestCompareAgenticNodeInit:
    """Tests for CompareAgenticNode initialization with real dependencies."""

    def test_compare_init(self, real_agent_config, mock_llm_create):
        """Node can be initialized with real config."""
        node = _create_compare_node(real_agent_config)

        assert node.configured_node_name == "compare"
        assert node.get_node_name() == "compare"

    def test_compare_has_db_tools(self, real_agent_config, mock_llm_create):
        """Node has real database tools from DBFuncTool."""
        node = _create_compare_node(real_agent_config)

        tool_names = [t.name for t in node.tools]
        assert "list_tables" in tool_names
        assert "execute_sql" in tool_names
        assert "describe_table" in tool_names

    def test_compare_max_turns(self, real_agent_config, mock_llm_create):
        """max_turns is read from agentic_nodes config (5 in test config)."""
        node = _create_compare_node(real_agent_config)
        assert node.max_turns == 5  # Set in conftest real_agent_config

    def test_compare_node_name_override(self, real_agent_config, mock_llm_create):
        """Node name can be overridden."""
        node = _create_compare_node(real_agent_config, node_name="compare_v2")
        assert node.get_node_name() == "compare_v2"


# ===========================================================================
# Test Execution
# ===========================================================================


@pytest.mark.component
@pytest.mark.llm_harness
class TestCompareAgenticNodeExecution:
    """Tests for CompareAgenticNode.execute_stream() with real tools."""

    @pytest.mark.asyncio
    async def test_compare_simple_comparison(self, real_agent_config, mock_llm_create):
        """execute_stream with a JSON comparison response."""
        node = _create_compare_node(real_agent_config)

        response_content = json.dumps(
            {
                "explanation": "The SQL correctly aggregates average SAT reading score.",
                "suggest": "No changes needed.",
            }
        )
        mock_llm_create.reset(
            responses=[
                build_simple_response(response_content),
            ]
        )
        node.model = mock_llm_create

        node.input = _create_compare_input()

        actions = []
        async for action in node.execute_stream():
            actions.append(action)

        # Verify action sequence
        assert len(actions) >= 2
        roles = [a.role for a in actions]
        assert ActionRole.USER in roles

        # Final action should be SUCCESS with comparison result
        final = actions[-1]
        assert final.status == ActionStatus.SUCCESS
        assert final.action_type == "compare_response"

        # Verify result data in final action output
        output = final.output
        assert output["success"] is True
        assert "explanation" in output
        assert "suggest" in output

    @pytest.mark.parametrize("resume", [False, True], ids=["reused-node", "resumed-node"])
    @pytest.mark.parametrize("sql_visible", [True, False], ids=["sql-allowed", "sql-denied"])
    @pytest.mark.asyncio
    async def test_compare_cold_and_cached_turn_use_the_same_tools(
        self, real_agent_config, mock_llm_create, resume, sql_visible
    ):
        from unittest.mock import patch

        from datus.tools.permission.permission_config import PermissionConfig, PermissionRule

        real_agent_config.restrict_tool_visibility = True
        real_agent_config.permissions_config = PermissionConfig(
            default_permission="allow",
            rules=[
                PermissionRule(tool="db_tools", pattern="execute_sql", permission="allow" if sql_visible else "deny")
            ],
        )
        response = build_simple_response(json.dumps({"explanation": "The query matches.", "suggest": ""}))
        mock_llm_create.reset(responses=[response, response])
        node = _create_compare_node(real_agent_config)
        assert "execute_sql" in {tool.name for tool in node.tools}
        node.input = _create_compare_input()
        first_actions = [action async for action in node.execute_stream()]
        assert first_actions[-1].status == ActionStatus.SUCCESS
        first = mock_llm_create.call_history[-1]
        snapshot = node.session_manager.load_system_prompt_snapshot(node.session_id)
        assert ("execute_sql" in first["tools"]) == sql_visible
        assert ("Use `execute_sql` to verify" in first["instruction"]) == sql_visible
        assert ("Compare the SQL statically" in first["instruction"]) == (not sql_visible)
        assert snapshot["compare_can_execute_sql"] == str(sql_visible)
        assert snapshot["prompt"] == first["instruction"]

        if resume:
            session_id = node.session_id
            await node.aclose()
            node = _create_compare_node(real_agent_config, session_id=session_id)
        try:
            node.input = _create_compare_input()
            with patch.object(node, "_get_system_prompt", wraps=node._get_system_prompt) as render:
                second_actions = [action async for action in node.execute_stream()]
            assert second_actions[-1].status == ActionStatus.SUCCESS
            render.assert_not_called()
            second = mock_llm_create.call_history[-1]
            assert first["instruction"] == second["instruction"]
            assert first["tools"] == second["tools"]
            assert {"describe_table", "ask_user"} <= set(second["tools"])
        finally:
            await node.aclose()

    @pytest.mark.asyncio
    async def test_compare_with_tool_calls(self, real_agent_config, mock_llm_create):
        """LLM calls read_query tool to verify, then responds with comparison."""
        node = _create_compare_node(real_agent_config)

        response_content = json.dumps(
            {
                "explanation": "After checking the table, the SQL is correct.",
                "suggest": "Consider adding an index on AvgScrRead column.",
            }
        )
        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[
                        MockToolCall(
                            name="execute_sql",
                            arguments=json.dumps({"sql": "SELECT COUNT(*) FROM satscores"}),
                        ),
                    ],
                    content=response_content,
                ),
            ]
        )
        node.model = mock_llm_create
        node.input = _create_compare_input()

        actions = []
        async for action in node.execute_stream():
            actions.append(action)

        # Should include TOOL actions from real tool execution
        tool_actions = [a for a in actions if a.role == ActionRole.TOOL]
        assert len(tool_actions) >= 2  # PROCESSING + SUCCESS for the tool call

        # Verify read_query was actually executed against real SQLite
        tool_success_actions = [a for a in tool_actions if a.status == ActionStatus.SUCCESS]
        assert len(tool_success_actions) >= 1

        # Final action should still be SUCCESS
        assert actions[-1].status == ActionStatus.SUCCESS
        assert actions[-1].action_type == "compare_response"

    @pytest.mark.asyncio
    async def test_compare_input_not_set_raises(self, real_agent_config, mock_llm_create):
        """Should raise DatusException(COMMON_FIELD_REQUIRED) when input is not set."""
        from datus.utils.exceptions import DatusException

        node = _create_compare_node(real_agent_config)
        node.input = None

        with pytest.raises(DatusException, match="Missing required field"):
            async for _ in node.execute_stream():
                pass

    @pytest.mark.asyncio
    async def test_compare_wrong_input_type_raises(self, real_agent_config, mock_llm_create):
        """Wrong input type now propagates via the model layer or template hook.

        Pre-refactor Compare's own execute_stream rejected non-CompareInput with
        an explicit ``ValueError``. The unified template no longer enforces the
        ``isinstance`` check — Pydantic at ``setup_input`` time already guards
        it and the agentic_node base catches downstream errors and wraps them
        into the standard error result. This test now exercises the error path:
        a bad input flows through and produces a FAILED final action.
        """
        node = _create_compare_node(real_agent_config)
        # Set input to an invalid type (a plain string)
        node.input = "not a CompareInput"

        # The string lacks ``model_dump`` so the template raises while building
        # the initial action — surface that as a DatusException-or-AttributeError
        # depending on Python version; either signals "bad input".
        with pytest.raises((AttributeError, TypeError)):
            async for _ in node.execute_stream():
                pass


@pytest.mark.acceptance
@pytest.mark.llm_harness
class TestCompareProductFlowAcceptance:
    """Deterministic coverage for compare's SQL verification path."""

    @pytest.mark.asyncio
    async def test_compare_verifies_sql_with_real_read_query_tool(self, real_agent_config, mock_llm_create):
        node = _create_compare_node(real_agent_config)

        mock_llm_create.reset(
            responses=[
                build_tool_then_response(
                    tool_calls=[
                        MockToolCall(
                            name="execute_sql",
                            arguments={"sql": "SELECT COUNT(*) AS row_count FROM satscores"},
                        ),
                    ],
                    content=json.dumps(
                        {
                            "explanation": "The SQL can be verified against satscores and answers the request.",
                            "suggest": "Keep the aggregate query unchanged.",
                            "output": "verified",
                        }
                    ),
                )
            ]
        )
        node.model = mock_llm_create
        node.input = _create_compare_input()

        actions = []
        async for action in node.execute_stream():
            actions.append(action)

        execute_sql_results = [item for item in mock_llm_create.tool_results if item["tool"] == "execute_sql"]
        assert len(execute_sql_results) == 1
        assert execute_sql_results[0]["executed"] is True
        assert "row_count" in str(execute_sql_results[0]["output"])
        assert "Use `execute_sql` to verify behavioral differences" in mock_llm_create.call_history[0]["instruction"]
        assert actions[-1].status == ActionStatus.SUCCESS
        assert actions[-1].output["success"] is True
        assert "aggregate query" in actions[-1].output["suggest"]


# ===========================================================================
# Test Static/Utility Methods
# ===========================================================================


class TestCompareStaticMethods:
    """Tests for CompareAgenticNode static methods."""

    def test_parse_comparison_output_dict(self, real_agent_config, mock_llm_create):
        """_parse_comparison_output returns dict as-is."""
        from datus.agent.node.compare_agentic_node import CompareAgenticNode

        result = CompareAgenticNode._parse_comparison_output({"explanation": "Good", "suggest": "None needed"})
        assert result["explanation"] == "Good"
        assert result["suggest"] == "None needed"

    @pytest.mark.parametrize("invalid", [None, ["Mismatch"]])
    def test_invalid_comparison_field_uses_fallback(self, invalid):
        from datus.agent.node.compare_agentic_node import CompareAgenticNode

        payload = {"explanation": invalid, "suggest": "Add a filter"}
        for raw_output in (payload, json.dumps(payload)):
            parsed = CompareAgenticNode._parse_comparison_output(raw_output)
            assert parsed["suggest"] == "Please verify the response format manually."

    @pytest.mark.parametrize("field", ["explanation", "suggest"])
    def test_present_empty_string_preserves_missing_field_default(self, field):
        from datus.agent.node.compare_agentic_node import CompareAgenticNode

        payload = {field: ""}
        for raw_output in (payload, json.dumps(payload)):
            assert CompareAgenticNode._parse_comparison_output(raw_output) == payload

    def test_parse_comparison_output_none(self, real_agent_config, mock_llm_create):
        """_parse_comparison_output returns empty dict for None."""
        from datus.agent.node.compare_agentic_node import CompareAgenticNode

        result = CompareAgenticNode._parse_comparison_output(None)
        assert result == {}

    @pytest.mark.parametrize("fenced", [False, True])
    def test_parse_comparison_output_json_string(self, fenced):
        from datus.agent.node.compare_agentic_node import CompareAgenticNode

        expected = {"explanation": "Unfiltered sales total 350 instead of 150.", "suggest": "Filter by East region."}
        payload = json.dumps(expected)
        if fenced:
            payload = f"```json\n{payload}\n```"
        assert CompareAgenticNode._parse_comparison_output(payload) == expected

    def test_prepare_prompt_components(self, real_agent_config, mock_llm_create):
        """_prepare_prompt_components returns system instruction, user prompt, and messages."""
        from datus.agent.node.compare_agentic_node import CompareAgenticNode

        compare_input = _create_compare_input()

        node = CompareAgenticNode(node_name="compare", agent_config=real_agent_config)
        system_instruction, user_prompt, messages = node._prepare_prompt_components(
            compare_input, agent_config=real_agent_config
        )

        # System instruction should be a non-empty string from the real template
        assert isinstance(system_instruction, str)
        assert "compare" in system_instruction.lower()

        # User prompt should contain task-related text
        assert isinstance(user_prompt, str)
        assert compare_input.sql_task.task in user_prompt

        # Messages should have system and user entries
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
