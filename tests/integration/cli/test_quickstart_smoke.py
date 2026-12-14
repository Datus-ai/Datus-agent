# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Documented CLI onboarding with the bundled DuckDB demo and chat-node checks on SQLite."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import duckdb
import pytest
import yaml

from datus.agent.node.chat_agentic_node import ChatAgenticNode
from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus
from datus.schemas.chat_agentic_node_models import ChatNodeInput
from datus.utils.loggings import get_logger
from tests.conftest import TEST_CONF_DIR

logger = get_logger(__name__)


def _text(value) -> str:
    """CLI output as text; a timed-out ``subprocess.run`` may carry partial output as bytes."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def _init_diagnostics(run, workspace: Path, limit: int = 6000) -> str:
    """Summarize an /init run (or its ``TimeoutExpired``) for assertion messages."""
    written = sorted(
        path.relative_to(workspace).as_posix()
        for path in workspace.rglob("*")
        if path.is_file() and ".datus" not in path.relative_to(workspace).parts
    )
    return (
        f"/init did not produce the expected project files. Workspace files: {written}\n"
        f"--- CLI stdout (last {limit} chars) ---\n{_text(run.stdout)[-limit:]}\n"
        f"--- CLI stderr (last {limit // 3} chars) ---\n{_text(run.stderr)[-(limit // 3) :]}"
    )


# Database (read) tools the quickstart chat path must expose so a fresh user's
# natural-language question can be answered with SQL against a local datasource.
EXPECTED_DB_TOOLS = ("execute_sql", "list_tables", "describe_table")


@pytest.mark.nightly
@pytest.mark.product_e2e
@pytest.mark.timeout(900)
def test_quickstart_initializes_project_and_answers_after_reopen(managed_plugin_runtime, tmp_path, monkeypatch):
    """Use the public REPL to select the demo database and model, run /init, then reopen for a real SQL question."""
    assert os.environ.get("DEEPSEEK_API_KEY"), "Quickstart needs a live DeepSeek account"
    workspace = tmp_path / "project"
    workspace.mkdir()
    home = managed_plugin_runtime.home / ".datus"
    samples = home / "sample"
    samples.mkdir(parents=True)
    demo = samples / "duckdb-demo.duckdb"
    shutil.copyfile(Path(__file__).resolve().parents[3] / "datus/sample_data/duckdb-demo.duckdb", demo)
    with duckdb.connect(str(demo), read_only=True) as oracle:
        count = oracle.execute("SELECT COUNT(*) FROM gold_vs_bitcoin WHERE bitcoin > gold").fetchone()[0]
    assert count > 0
    # Seed the installed demo datasource; project selection and documentation must be created by the CLI.
    base = yaml.safe_load((TEST_CONF_DIR / "agent.yml").read_text())["agent"]
    agent = {
        "home": str(home),
        "project_root": str(workspace),
        "project_name": "nightly_quickstart",
        "models": {"deepseek": base["models"]["deepseek"]},
        "providers": {"deepseek": {"api_key": "${DEEPSEEK_API_KEY}"}},
        "services": {
            "datasources": {
                "scratch": {"type": "sqlite", "uri": str(tmp_path / "scratch.db"), "default": True},
                "demo": {"type": "duckdb", "uri": str(demo)},
            }
        },
        "observability": base.get("observability", {}),
    }
    conf = home / "conf"
    conf.mkdir()
    (conf / "agent.yml").write_text(yaml.safe_dump({"agent": agent}, sort_keys=False))
    model = os.environ["CI_DEEPSEEK_MODEL_NAME"]
    monkeypatch.setenv("DATUS_TUI", "0")
    try:
        run = managed_plugin_runtime.run(
            "--permission-mode",
            "dangerous",
            cwd=workspace,
            timeout=560,
            stdin=(
                f"/datasource demo\n/model deepseek/{model}\n"
                "/init Document only the gold_vs_bitcoin table and its time, gold, and bitcoin fields. "
                "Use the live schema and write the project map and a domain knowledge document.\n"
            ),
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail("/init timed out. " + _init_diagnostics(exc, workspace), pytrace=False)
    project = yaml.safe_load((workspace / ".datus/config.yml").read_text())
    assert project["default_datasource"] == "demo"
    assert project["target"] == {"provider": "deepseek", "model": model}
    assert "Init execution: returned" in run.stdout, _init_diagnostics(run, workspace)
    assert (workspace / "AGENTS.md").is_file(), _init_diagnostics(run, workspace)
    project_map = (workspace / "AGENTS.md").read_text()
    domain_docs = [path for path in (workspace / "knowledge").glob("*.md") if path.name != "pending-questions.md"]
    assert any(
        path.relative_to(workspace).as_posix() in project_map and "gold_vs_bitcoin" in path.read_text().lower()
        for path in domain_docs
    ), "The generated map must point to a document grounded in the selected table"

    # No datasource, model or config flags on restart: resolve all three from the user's saved project.
    answer = managed_plugin_runtime.run(
        "--print",
        "Use execute_sql to count the gold_vs_bitcoin rows where bitcoin is greater than gold. Report the exact count.",
        cwd=workspace,
        timeout=260,
    )
    messages = [json.loads(line) for line in answer.stdout.splitlines() if line.strip()]
    results = [
        item["payload"]["result"]
        for message in messages
        for item in message["content"]
        if item["type"] == "call-tool-result" and item["payload"]["toolName"] == "execute_sql"
    ]
    result_objects = [json.loads(result) if isinstance(result, str) else result for result in results]
    expected = re.compile(rf"\b{count}\b")
    assert any(
        result.get("success") == 1 and expected.search(str(result.get("result"))) for result in result_objects
    ), result_objects
    answers = [
        item["payload"]["content"]
        for message in messages
        if message["role"] == "assistant" and message.get("depth", 0) == 0
        for item in message["content"]
        if item["type"] == "markdown"
    ]
    assert answers and expected.search(answers[-1]), (
        "The final CLI response must contain the independently computed count"
    )


@pytest.mark.nightly
class TestQuickstartChatInitialization:
    """Deterministic checks for the quickstart chat node (no LLM)."""

    def test_chat_node_exposes_sql_tools_on_quickstart_datasource(self, nightly_agent_config):
        """The chat node initializes with the SQL read tools the quickstart relies on."""
        node = ChatAgenticNode(
            node_id="quickstart_smoke_init",
            description="Quickstart smoke initialization check",
            node_type="chat",
            agent_config=nightly_agent_config,
        )

        assert node.get_node_name() == "chat", f"Expected node name 'chat', got '{node.get_node_name()}'"

        tool_names = [tool.name for tool in node.tools]
        for expected in EXPECTED_DB_TOOLS:
            assert expected in tool_names, f"Missing quickstart SQL tool '{expected}', got: {tool_names}"

        logger.info(f"Quickstart chat node initialized with {len(tool_names)} tools: {tool_names}")


@pytest.mark.nightly
@pytest.mark.product_e2e
class TestQuickstartChatSmoke:
    """Real-LLM end-to-end smoke for the documented quickstart chat path."""

    @pytest.mark.asyncio
    @pytest.mark.timeout(300)
    @pytest.mark.skipif(not os.getenv("DEEPSEEK_API_KEY"), reason="DEEPSEEK_API_KEY not set")
    async def test_quickstart_natural_language_question_answered_with_sql(self, nightly_agent_config):
        """A fresh NL question is answered successfully and is backed by a SQL read."""
        node = ChatAgenticNode(
            node_id="quickstart_smoke_e2e",
            description="Quickstart smoke end-to-end check",
            node_type="chat",
            agent_config=nightly_agent_config,
        )

        node.input = ChatNodeInput(
            user_message="How many schools are there?",
            max_turns=15,
        )

        action_manager = ActionHistoryManager()
        actions = []
        async for action in node.execute_stream(action_manager):
            actions.append(action)
            logger.info(f"Action: role={action.role}, status={action.status}, type={action.action_type}")

        assert len(actions) >= 2, f"Expected at least 2 actions (user + result), got {len(actions)}"

        assert actions[0].role == ActionRole.USER, f"First action should be USER, got {actions[0].role}"

        final_action = actions[-1]
        assert final_action.status == ActionStatus.SUCCESS, (
            f"Final action should be SUCCESS, got {final_action.status}: {final_action.output}"
        )

        successful_tool_actions = [
            action for action in actions if action.role == ActionRole.TOOL and action.status == ActionStatus.SUCCESS
        ]
        assert len(successful_tool_actions) >= 1, (
            f"Quickstart answer must be backed by at least one successful TOOL action, "
            f"got tool actions: {[(a.action_type, a.status) for a in actions if a.role == ActionRole.TOOL]}"
        )

        sql_read_actions = [
            a for a in successful_tool_actions if "query" in a.action_type.lower() or "sql" in a.action_type.lower()
        ]
        assert len(sql_read_actions) >= 1, (
            f"Quickstart answer must execute a SQL read tool, "
            f"successful tool action types: {[a.action_type for a in successful_tool_actions]}"
        )
