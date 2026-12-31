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

import csv
import hashlib
import io
import sqlite3

import pytest

from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode
from datus.configuration.node_type import NodeType
from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus
from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeInput
from datus.tools.func_tool.semantic_tools import metric_list_item_name
from datus.utils.loggings import get_logger
from datus.utils.query_result_text import parse_query_result_text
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

        result = node.semantic_tools.list_metrics(limit=50, offset=0)
        assert result.success == 1, f"list_metrics failed: {getattr(result, 'error', None)}"
        # The catalog page is text: one ``- name (display_name) -- description`` line per metric.
        metric_names = {
            metric_list_item_name(line) for line in str(result.result or "").splitlines() if line.startswith("- ")
        }
        assert {"school_count", "total_enrollment_k12"} <= metric_names, sorted(metric_names)

        config = bird_school_semantic_project
        model = config.path_manager.semantic_model_path(config.current_datasource) / "frpm.yml"
        revision = hashlib.sha256(model.read_bytes()).hexdigest()
        runtime = node.semantic_tools.runtime
        assert runtime.artifact_metric_binding("school_count")["model_revision"] == revision

        queried = node.semantic_tools.query_metrics(metrics=["school_count", "total_enrollment_k12"])
        assert queried.success == 1, f"query_metrics failed: {queried.error}"
        assert runtime.artifact_metric_binding("total_enrollment_k12")["model_revision"] == revision
        cached = node.semantic_tools.get_cached_query_metrics_result(parse_query_result_text(queried.result).result_id)
        assert cached["columns"] == ["school_count", "total_enrollment_k12"]
        assert cached["row_count"] == 1
        rows = list(csv.DictReader(io.StringIO(cached["csv"])))
        assert len(rows) == 1
        assert int(rows[0]["school_count"]) == 9986
        assert float(rows[0]["total_enrollment_k12"]) == 6199569.0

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

        source = bird_school_semantic_project.current_db_config().uri.removeprefix("sqlite:///")
        with sqlite3.connect(source) as db:
            schools, enrollment = db.execute(
                'SELECT COUNT(DISTINCT CDSCode), SUM("Enrollment (K-12)") FROM frpm'
            ).fetchone()
        answer = node.result.markdown_report
        for number in (schools, enrollment):
            assert number in reported_numbers(answer), answer
