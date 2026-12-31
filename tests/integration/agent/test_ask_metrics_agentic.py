# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Integration tests for AskMetricsAgenticNode (subagent ``subagent/ask_metrics.md``).

These tests drive the metric-QA loop against the bundled Dosi engine. The
deterministic test queries the fixture database; the second test also uses a
real LLM to answer a question.

The committed OSI model defines metrics over the ``frpm`` table of
california_schools.sqlite. Each test copies the database and semantic model
into a temporary project with its own knowledge base.
"""

import sqlite3

import pytest

from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode
from datus.configuration.node_type import NodeType
from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus
from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeInput
from datus.utils.loggings import get_logger
from tests.helpers.reported_numbers import reported_numbers

logger = get_logger(__name__)


def _build_node(agent_config) -> AskMetricsAgenticNode:
    return AskMetricsAgenticNode(
        node_id="ask_metrics_itest",
        description="Ask metrics integration test",
        node_type=NodeType.TYPE_ASK_METRICS,
        agent_config=agent_config,
        node_name="ask_metrics",
        execution_mode="workflow",
    )


@pytest.mark.nightly
@pytest.mark.product_e2e
class TestAskMetricsAgentic:
    """Ask Metrics against a real Dosi catalog and SQLite database."""

    def test_metric_catalog_is_available(self, bird_school_semantic_project):
        """Dosi loads the fixture and executes a real metric query."""
        node = _build_node(bird_school_semantic_project)

        assert node.startup_error is None, f"AskMetrics failed to start: {node.startup_error}"
        tool_names = {tool.name for tool in node.tools}
        assert "list_metrics" in tool_names, f"Missing list_metrics tool, got: {sorted(tool_names)}"
        assert "query_metrics" in tool_names, f"Missing query_metrics tool, got: {sorted(tool_names)}"

        tools = node.semantic_tools.engine_tools()
        metrics = ["school_count", "total_enrollment_k12"]
        listed = tools.call("list_metrics", {})
        assert listed.success == 1, listed.error
        assert all(metric in listed.result for metric in metrics), listed.result

        queried = tools.call("query_metrics", {"metrics": metrics})
        assert queried.success == 1, queried.error
        columns, values = (line.split(",") for line in queried.result.splitlines()[-2:])
        assert columns == metrics
        assert [float(value) for value in values] == [9986, 6199569]

    @pytest.mark.asyncio
    async def test_answers_metric_question_end_to_end(self, bird_school_semantic_project):
        """The agent lists metrics, queries one, and answers with a real number."""
        node = _build_node(bird_school_semantic_project)
        node.input = AskMetricsNodeInput(
            user_message=(
                "Using the available metrics, how many distinct schools are in the FRPM dataset, "
                "and what is the total K-12 enrollment? List the metrics first, then query them. Give exact counts."
            ),
        )

        from datus.tools.registry.dosi_catalog import dosi_tools

        node._prepare_turn_tools()
        mounted = {tool.name: tool.params_json_schema for tool in node.tools}
        query = mounted["query_metrics"]["properties"]
        for name in ("metrics", "group_by", "where_sql"):
            assert query[name] == dosi_tools()["query_metrics"].input_schema["properties"][name]
        assert {"get_query_metrics_result", "select_final_metric_result"}.isdisjoint(mounted)
        prompt = node._get_system_prompt()
        assert '<required_skill name="dosi-query">' in prompt
        assert '<skill name="dosi-attribution">' in prompt

        action_manager = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(action_manager):
            actions.append(action)
            logger.info("Action: role=%s status=%s type=%s", action.role, action.status, action.action_type)

        assert len(actions) >= 2, f"Should have at least 2 actions, got {len(actions)}"

        # First action is the USER request entering the loop.
        assert actions[0].role == ActionRole.USER
        assert actions[0].status == ActionStatus.PROCESSING

        successful_tools = {
            a.action_type for a in actions if a.role == ActionRole.TOOL and a.status == ActionStatus.SUCCESS
        }
        assert {"list_metrics", "query_metrics"} <= successful_tools, successful_tools
        assert node.result.success is True, node.result.error
        assert {tool.name: tool.params_json_schema for tool in node.tools if tool.name in dosi_tools()} == {
            name: schema for name, schema in mounted.items() if name in dosi_tools()
        }

        source = bird_school_semantic_project.current_db_config().uri.removeprefix("sqlite:///")
        with sqlite3.connect(source) as db:
            schools, enrollment = db.execute(
                'SELECT COUNT(DISTINCT CDSCode), SUM("Enrollment (K-12)") FROM frpm'
            ).fetchone()
        answer = node.result.markdown_report
        for number in (schools, enrollment):
            assert number in reported_numbers(answer), answer
