# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Integration tests for SchedulerAgenticNode.

Tests the scheduler subagent with real Airflow (Docker) + real LLM.
Requires:
- Airflow running on localhost:8080 (docker compose -f ../datus-scheduler-adapters/datus-scheduler-airflow/tests/integration/docker-compose.yml up -d)
- datus-scheduler-core package installed
- LLM API key (DEEPSEEK_API_KEY)
"""

import copy
import importlib.util
import json
import os
import re
import sqlite3

import pytest
import requests
import yaml

from datus.utils.loggings import get_logger

logger = get_logger(__name__)

AIRFLOW_URL = os.environ.get("AIRFLOW_URL", "http://localhost:8080/api/v1")
AIRFLOW_USER = os.environ.get("AIRFLOW_USER", "admin")
AIRFLOW_PASS = os.environ.get("AIRFLOW_PASSWORD", "admin")


def _is_airflow_running() -> bool:
    """Check if Airflow is reachable."""
    try:
        resp = requests.get(f"{AIRFLOW_URL}/health", auth=(AIRFLOW_USER, AIRFLOW_PASS), timeout=5)
        return resp.status_code == 200
    except Exception:
        return False


@pytest.fixture(scope="module")
def scheduler_deepseek_key():
    if not os.environ.get("DEEPSEEK_API_KEY"):
        if os.environ.get("DATUS_STRICT_NIGHTLY_REQUIREMENTS") == "1":
            pytest.fail("Scheduler nightly tests require DEEPSEEK_API_KEY", pytrace=False)
        pytest.skip("DEEPSEEK_API_KEY not set")


@pytest.fixture(scope="module")
def scheduler_agent_config(scheduler_deepseek_key):
    """Load acceptance config with scheduler agentic node configured."""
    if not _is_airflow_running():
        pytest.skip(f"Airflow not reachable at {AIRFLOW_URL}. Run docker compose up -d")
    for package_name in ("datus_scheduler_core", "datus_scheduler_airflow"):
        if importlib.util.find_spec(package_name) is None:
            raise AssertionError(f"{package_name} is required for scheduler nightly coverage")

    from tests.conftest import load_acceptance_config

    config = load_acceptance_config(datasource="bird_school")
    config.rag_base_path = "tests/data"
    config.agentic_nodes = copy.deepcopy(config.agentic_nodes)

    # Ensure scheduler agentic node is configured
    config.agentic_nodes["scheduler"] = {
        "system_prompt": "scheduler",
        "max_turns": 30,
        "scheduler_service": "airflow_local",
    }

    # Ensure scheduler service config points to the running Airflow
    config.services.schedulers = {
        "airflow_local": {
            "name": "airflow_local",
            "type": "airflow",
            "api_base_url": AIRFLOW_URL,
            "username": AIRFLOW_USER,
            "password": AIRFLOW_PASS,
            "dags_folder": "/tmp/dags",
            "dag_discovery_timeout": 60,
            "dag_discovery_poll_interval": 5,
        }
    }
    config.init_scheduler_services(config.services.schedulers)

    return config


@pytest.mark.nightly
class TestSchedulerAgenticInit:
    """Integration tests for SchedulerAgenticNode initialization with real Airflow."""

    def test_node_initialization_with_scheduler_tools(self, scheduler_agent_config):
        """Node initializes with scheduler tools connected to real Airflow."""
        from datus.agent.node.scheduler_agentic_node import SchedulerAgenticNode
        from datus.tools.func_tool.scheduler_tools import SchedulerTools

        node = SchedulerAgenticNode(
            agent_config=scheduler_agent_config,
            execution_mode="workflow",
        )

        assert node.get_node_name() == "scheduler"
        assert node.execution_mode == "workflow"
        assert isinstance(node.scheduler_tools, SchedulerTools)

        tool_names = [tool.name for tool in node.tools]
        logger.info(f"Scheduler node initialized with {len(node.tools)} tools: {tool_names}")

        # Core scheduler tools should be present
        assert "submit_sql_job" in tool_names, f"Missing submit_sql_job, got: {tool_names}"
        assert "list_scheduler_jobs" in tool_names, f"Missing list_scheduler_jobs, got: {tool_names}"
        assert "get_scheduler_job" in tool_names, f"Missing get_scheduler_job, got: {tool_names}"
        assert "trigger_scheduler_job" in tool_names, f"Missing trigger_scheduler_job, got: {tool_names}"

    def test_no_db_bi_tools_but_filesystem_tools_available(self, scheduler_agent_config):
        """Scheduler node should not expose DB/BI tools, but needs filesystem tools for workflow SQL files."""
        from datus.agent.node.scheduler_agentic_node import SchedulerAgenticNode

        node = SchedulerAgenticNode(
            agent_config=scheduler_agent_config,
            execution_mode="workflow",
        )

        tool_names = [tool.name for tool in node.tools]
        assert "list_tables" not in tool_names
        assert "read_query" not in tool_names
        assert "list_dashboards" not in tool_names
        assert "read_file" in tool_names
        assert "write_file" in tool_names
        assert "edit_file" in tool_names


@pytest.mark.nightly
@pytest.mark.product_e2e
class TestSchedulerAgenticExecution:
    """Integration tests for SchedulerAgenticNode execute_stream with real Airflow + LLM."""

    @pytest.mark.asyncio
    @pytest.mark.timeout(300)
    async def test_list_jobs(self, scheduler_agent_config):
        """execute_stream should list scheduler jobs from real Airflow."""
        from datus.agent.node.scheduler_agentic_node import SchedulerAgenticNode
        from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus
        from datus.schemas.scheduler_agentic_node_models import SchedulerNodeInput

        node = SchedulerAgenticNode(
            agent_config=scheduler_agent_config,
            execution_mode="workflow",
        )
        node.input = SchedulerNodeInput(
            user_message=(
                "Use list_scheduler_jobs to list scheduled jobs in Airflow. State how many jobs are present, "
                "on a separate line in the exact format Jobs: N, where N is the integer count."
            )
        )

        ahm = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(ahm):
            actions.append(action)
            logger.info(f"Action: role={action.role}, status={action.status}, type={action.action_type}")

        assert len(actions) >= 2, f"Should have at least 2 actions, got {len(actions)}"
        assert actions[0].role == ActionRole.USER
        assert actions[-1].status == ActionStatus.SUCCESS, (
            f"Last action should be SUCCESS, got {actions[-1].status}: {actions[-1].output}"
        )
        assert actions[-1].action_type == "scheduler_response"
        listings = [a for a in actions if a.action_type == "list_scheduler_jobs" and a.status == ActionStatus.SUCCESS]
        assert listings, "The agent must consult Airflow before reporting jobs"
        independent = requests.get(f"{AIRFLOW_URL}/dags", auth=(AIRFLOW_USER, AIRFLOW_PASS), timeout=10)
        independent.raise_for_status()
        total = independent.json()["total_entries"]
        counts = re.findall(r"(?im)^\s*jobs:\s*(\d+)\s*$", node.result.response.replace("*", "").replace("`", ""))
        assert counts == [str(total)], node.result.response


@pytest.mark.nightly
@pytest.mark.product_e2e
@pytest.mark.timeout(360)
def test_chat_reads_live_airflow_version_through_plugin(
    airflow_plugin_source, managed_plugin_runtime, scheduler_deepseek_key, tmp_path, monkeypatch
):
    """Exercise the documented main-agent/plugin entry point against the Compose service."""
    monkeypatch.setenv("AIRFLOW_PASSWORD", AIRFLOW_PASS)
    version = requests.get(f"{AIRFLOW_URL}/version", auth=(AIRFLOW_USER, AIRFLOW_PASS), timeout=10)
    version.raise_for_status()
    server_version = version.json()["version"]
    assert server_version

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with sqlite3.connect(workspace / "data.sqlite") as db:
        db.execute("CREATE TABLE sample(id INTEGER)")
    managed_plugin_runtime.install(airflow_plugin_source)
    plugin_home = managed_plugin_runtime.home / ".datus"
    config_file = plugin_home / "conf" / "agent.yml"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(
        yaml.safe_dump(
            {
                "agent": {
                    "home": str(plugin_home),
                    "project_root": str(workspace),
                    "project_name": "nightly_airflow",
                    "target": "deepseek",
                    "models": {
                        "deepseek": {
                            "type": "deepseek",
                            "model": "${CI_DEEPSEEK_MODEL_NAME:-deepseek-v4-flash}",
                            "api_key": "${DEEPSEEK_API_KEY}",
                        }
                    },
                    "nodes": {"chat": {"model": "deepseek"}},
                    "services": {"datasources": {"sample": {"type": "sqlite", "uri": str(workspace / "data.sqlite")}}},
                    "plugins": {
                        "airflow": {
                            "local": {
                                "default": True,
                                "api_base_url": AIRFLOW_URL,
                                "username": AIRFLOW_USER,
                                "password": "${AIRFLOW_PASSWORD}",
                                "allow_commands": "version",
                            }
                        }
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    # The config sits at the isolated HOME's default path, so the CLI and the plugin subprocess it
    # spawns resolve the same file without --config. Passing --config to the CLI invites the model to
    # copy it into `datus airflow ...`, which the permission rules never auto-allow by design.
    run = managed_plugin_runtime.run(
        "--datasource",
        "sample",
        "--print",
        "Use the installed Airflow plugin's version command on profile local, "
        "run as `datus airflow --profile local version` without `--config` "
        "(this session's configuration is already active). "
        "What exact Apache Airflow server version is running there?",
        cwd=workspace,
        timeout=300,
    )
    contents = [item for line in run.stdout.splitlines() if line.strip() for item in json.loads(line)["content"]]
    commands = [
        item["payload"].get("toolParams", {}).get("command", "")
        for item in contents
        if item["type"] == "call-tool" and item["payload"].get("toolName") == "bash"
    ]
    assert any("datus airflow" in command and "version" in command for command in commands), commands
    answers = [item["payload"]["content"] for item in contents if item["type"] == "markdown"]
    assert answers and server_version in answers[-1], answers
