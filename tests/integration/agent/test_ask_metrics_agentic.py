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
import io
import os
import shutil
import sqlite3
from pathlib import Path

import pytest

from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode
from datus.configuration.agent_config_loader import load_agent_config
from datus.configuration.node_type import NodeType
from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus
from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeInput
from datus.utils.loggings import get_logger
from datus.utils.query_result_text import parse_query_result_text
from tests.conftest import TEST_CONF_DIR, isolate_bird_sqlite_databases
from tests.helpers.reported_numbers import reported_numbers

logger = get_logger(__name__)

# Committed fixture semantic model dir (tests/data/semantic_models/bird_school).
FIXTURE_SEMANTIC_MODELS_DIR = Path(__file__).parents[2] / "data" / "semantic_models" / "bird_school"


@pytest.fixture
def ask_metrics_agent_config(tmp_path, monkeypatch):
    """Keep the subject tree, Dosi catalog and SQLite database in the same isolated project."""
    acceptance_config = Path(os.getenv("DATUS_ACCEPTANCE_CONFIG", str(TEST_CONF_DIR / "agent.yml"))).resolve()
    monkeypatch.chdir(tmp_path)
    config = load_agent_config(
        config=str(acceptance_config),
        datasource="bird_school",
        project_root=str(tmp_path),
        home=str(tmp_path / "home"),
        reload=True,
        force=True,
        yes=True,
    )
    isolate_bird_sqlite_databases(config, tmp_path, ("california_schools",))
    model_dir = config.path_manager.semantic_model_path(config.current_datasource)
    shutil.copy2(FIXTURE_SEMANTIC_MODELS_DIR / "frpm.yml", model_dir / "frpm.yml")
    return config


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

    def test_metric_catalog_is_available(self, ask_metrics_agent_config):
        """Dosi loads the fixture and executes a real metric query."""
        node = _build_node(ask_metrics_agent_config)

        assert node.startup_error is None, f"AskMetrics failed to start: {node.startup_error}"
        tool_names = {tool.name for tool in node.tools}
        assert "list_metrics" in tool_names, f"Missing list_metrics tool, got: {sorted(tool_names)}"
        assert "query_metrics" in tool_names, f"Missing query_metrics tool, got: {sorted(tool_names)}"

        result = node.semantic_tools.list_metrics(limit=50, offset=0)
        assert result.success == 1, f"list_metrics failed: {getattr(result, 'error', None)}"
        # The catalog page is text: one ``- name -- description`` line per metric.
        metric_names = {
            line[2:].split(" -- ", 1)[0] for line in str(result.result or "").splitlines() if line.startswith("- ")
        }
        assert {"school_count", "total_enrollment_k12"} <= metric_names, sorted(metric_names)

        queried = node.semantic_tools.query_metrics(metrics=["school_count", "total_enrollment_k12"])
        assert queried.success == 1, f"query_metrics failed: {queried.error}"
        cached = node.semantic_tools.get_cached_query_metrics_result(parse_query_result_text(queried.result).result_id)
        assert cached["columns"] == ["school_count", "total_enrollment_k12"]
        assert cached["row_count"] == 1
        rows = list(csv.DictReader(io.StringIO(cached["csv"])))
        assert len(rows) == 1
        assert int(rows[0]["school_count"]) == 9986
        assert float(rows[0]["total_enrollment_k12"]) == 6199569.0

    @pytest.mark.asyncio
    async def test_answers_metric_question_end_to_end(self, ask_metrics_agent_config):
        """The agent lists metrics, queries one, and answers with a real number."""
        node = _build_node(ask_metrics_agent_config)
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

        source = ask_metrics_agent_config.current_db_config().uri.removeprefix("sqlite:///")
        with sqlite3.connect(source) as db:
            schools, enrollment = db.execute(
                'SELECT COUNT(DISTINCT CDSCode), SUM("Enrollment (K-12)") FROM frpm'
            ).fetchone()
        answer = node.result.markdown_report
        for number in (schools, enrollment):
            assert number in reported_numbers(answer), answer
