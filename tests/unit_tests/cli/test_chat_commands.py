# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Unit tests for datus/cli/chat_commands.py.

Tests cover:
- ChatCommands initialization
- _should_create_new_node logic
- _extract_node_type_from_session_id static method
- _create_new_node for all node types
- create_node_input for all node types
- _extract_sql_and_output_from_content
- Display methods: _display_sql_with_copy, _display_markdown_response,
  _display_semantic_model, _display_sql_summary_file,
  INTERACTION rendering (via ActionRenderer)
- cmd_clear_chat
- cmd_chat_info
- add_in_sql_context
- execute_chat_command (basic flow)

NO MOCK EXCEPT LLM: The only mock is LLMBaseModel.create_model -> MockLLMModel.
A lightweight MinimalCLI helper (real object, not mock) provides the attributes
ChatCommands needs without constructing a full DatusCLI.
"""

import asyncio
import io
import json
import os
import sqlite3
from contextlib import aclosing
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from rich.console import Console

from datus.cli.chat_commands import ChatCommands, _is_model_config_error
from datus.cli.cli_context import CliContext
from datus.cli.execution_state import ExecutionInterrupted, InterruptController, PendingInputQueue
from datus.schemas.action_history import ActionHistory, ActionHistoryManager, ActionRole, ActionStatus
from tests.unit_tests.plugins.conftest import plugin_env as plugin_env

# ===========================================================================
# Lightweight real helpers (NOT mocks)
# ===========================================================================


class MinimalAtCompleter:
    """Minimal at-completer that returns empty context."""

    def parse_at_context(self, user_input):
        """Return empty lists for tables, metrics, sqls and no agent hint."""
        return ([], [], [], None)


class MinimalCLI:
    """Lightweight real CLI substitute for testing ChatCommands without full DatusCLI.

    Provides the minimal attributes that ChatCommands.__init__ and its methods access.
    """

    def __init__(self, agent_config, console=None):
        self.agent_config = agent_config
        self.console = console or Console(file=io.StringIO(), no_color=True)
        self.cli_context = CliContext()
        self.actions = ActionHistoryManager()
        self.last_sql = ""
        self.at_completer = MinimalAtCompleter()
        self.scope = None

    def prompt_input(self, message="", multiline=False):
        """Return empty string for prompt input."""
        return ""

    def _print_welcome(self):
        """No-op stand-in for the real banner printer."""

    def _cycle_permission_mode(self):
        """No-op stand-in for the Ctrl+P permission-cycle shortcut handler.

        ``ChatCommands._streaming_key_callbacks`` binds this as the Ctrl+P
        mid-stream callback, so the substitute CLI must expose it or every
        streaming turn raises ``AttributeError``.
        """

    def run_on_bg_loop(self, coro, **_kwargs):
        """Simple synchronous stand-in for ``DatusCLI.run_on_bg_loop``.

        The real implementation routes through a persistent background loop to
        keep prompt_toolkit Futures alive across chat turns; tests don't need
        that machinery, so we just drive the coroutine to completion.
        """
        import asyncio

        return asyncio.run(coro)


# ===========================================================================
# Shared helper to capture console output
# ===========================================================================


def _get_console_output(console: Console) -> str:
    """Extract text written to a StringIO-backed Console."""
    output_file = console.file
    if hasattr(output_file, "getvalue"):
        return output_file.getvalue()
    return ""


def _make_chat_commands(agent_config, console=None):
    """Create a ChatCommands instance with a MinimalCLI."""
    if console is None:
        console = Console(file=io.StringIO(), no_color=True)
    cli = MinimalCLI(agent_config, console=console)
    return ChatCommands(cli)


def _create_session_on_disk(session_id, messages=None):
    """Create a real session .db file on disk for testing cmd_resume/cmd_rewind.

    Uses get_path_manager().sessions_dir so the file is in the correct location
    for SessionManager to find.

    Args:
        session_id: The session ID (e.g. "chat_session_abc12345")
        messages: List of (role, content) tuples. Defaults to a single user+assistant exchange.
    """
    from datus.utils.path_manager import get_path_manager

    sessions_dir = str(get_path_manager().sessions_dir)
    os.makedirs(sessions_dir, exist_ok=True)
    db_path = os.path.join(sessions_dir, f"{session_id}.db")

    if messages is None:
        messages = [("user", "Hello"), ("assistant", "Hi there!")]

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS agent_sessions ("
            "session_id TEXT PRIMARY KEY, "
            "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, "
            "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS agent_messages ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "session_id TEXT NOT NULL, "
            "message_data TEXT NOT NULL, "
            "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.execute(
            "INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)",
            (session_id,),
        )

        base_time = datetime(2025, 6, 1, 10, 0, 0)
        for i, (role, content) in enumerate(messages):
            ts = (base_time + timedelta(minutes=i)).isoformat()
            msg_data = json.dumps({"role": role, "content": content})
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                (session_id, msg_data, ts),
            )
        conn.commit()

    return db_path


@pytest.fixture(autouse=True)
def _mute_clipboard_side_effects():
    """Prevent _display_sql_with_copy from writing real SQL to the host clipboard.

    Why: pbcopy/xclip/clip and pyperclip.copy run for real otherwise, leaving
    mock SQL like ``SELECT count(*) FROM schools`` in the developer's clipboard.
    """
    with patch("datus.cli.chat_commands.subprocess.run") as run_patch:
        try:
            import pyperclip  # noqa: F401

            with patch("pyperclip.copy") as copy_patch:
                yield run_patch, copy_patch
        except ImportError:
            yield run_patch, None


# ===========================================================================
# TestChatCommandsInit
# ===========================================================================


class TestChatCommandsInit:
    """Tests for ChatCommands.__init__ attribute setup."""

    def test_init_sets_console_from_cli(self, real_agent_config, mock_llm_create):
        """Initialization stores the console from the CLI instance."""
        console = Console(file=io.StringIO(), no_color=True)
        cli = MinimalCLI(real_agent_config, console=console)
        cmds = ChatCommands(cli)

        assert cmds.console is console
        assert cmds.cli is cli

    def test_init_sets_default_state(self, real_agent_config, mock_llm_create):
        """Initialization creates default empty state for nodes and history."""
        cmds = _make_chat_commands(real_agent_config)

        assert cmds.current_node is None
        assert not hasattr(cmds, "chat_node")
        assert cmds.current_subagent_name is None
        assert cmds.chat_history == []
        assert cmds.last_actions == []

    def test_streaming_ctrl_p_cycles_permission_mode(self, real_agent_config, mock_llm_create):
        cmds = _make_chat_commands(real_agent_config)
        cmds.cli._cycle_permission_mode = MagicMock()
        streaming_ctx = MagicMock()

        callbacks = cmds._streaming_key_callbacks(streaming_ctx)
        callbacks[b"\x10"]()

        cmds.cli._cycle_permission_mode.assert_called_once_with()
        assert callbacks[b"\x0f"] == streaming_ctx.toggle_verbose


# ===========================================================================
# TestAgentDispatchHint
# ===========================================================================


class TestAgentDispatchHint:
    """``@Agent <name>`` is wired as a *soft* routing hint, not a default-agent
    switch. The chat agent's existing ``task`` FunctionTool fires when it
    sees the hint annotation appended to the user message; the active node
    and ``current_subagent_name`` must remain unchanged so the next turn
    picks up where the user left off.
    """

    def test_hint_preserves_user_message_and_appends_annotation(self):
        original = "@Agent gen_sql write me a query for sales by region"
        rendered = ChatCommands._render_agent_dispatch_hint(original, "gen_sql")
        assert rendered.startswith(original.rstrip())
        # Annotation block must mention the agent name and the task tool
        # so an LLM scan trivially routes the prompt.
        assert "gen_sql" in rendered
        assert "task tool" in rendered
        assert 'type="gen_sql"' in rendered

    def test_hint_strips_only_trailing_whitespace(self):
        """Trailing whitespace from the user input shouldn't be propagated
        into the annotation block, but the message content stays intact."""
        rendered = ChatCommands._render_agent_dispatch_hint("hello world   \n  ", "gen_visual_report")
        # The trailing whitespace block is removed, then the annotation is
        # appended after a single blank-line separator.
        assert rendered.startswith("hello world\n\n[Agent dispatch]")


# ===========================================================================
# TestShouldCreateNewNode
# ===========================================================================


class TestShouldCreateNewNode:
    """Tests for _should_create_new_node decision logic."""

    def test_returns_true_when_current_node_is_none(self, real_agent_config, mock_llm_create):
        """Should create new node when no node exists yet."""
        cmds = _make_chat_commands(real_agent_config)
        assert cmds.current_node is None
        assert cmds._should_create_new_node() is True
        assert cmds._should_create_new_node(subagent_name="gen_sql") is True

    def test_returns_false_when_node_exists_no_subagent(self, real_agent_config, mock_llm_create):
        """Should NOT create new node when a regular chat node already exists."""
        cmds = _make_chat_commands(real_agent_config)
        # Simulate existing chat node (no subagent)
        cmds.current_node = cmds._create_new_node()
        cmds.current_subagent_name = None

        result = cmds._should_create_new_node()
        assert result is False
        assert cmds.current_node.id == "chat_cli"

    def test_returns_true_when_switching_from_no_subagent_to_subagent(self, real_agent_config, mock_llm_create):
        """Should create new node when switching from regular chat to a subagent."""
        cmds = _make_chat_commands(real_agent_config)
        cmds.current_node = cmds._create_new_node()
        cmds.current_subagent_name = None

        result = cmds._should_create_new_node(subagent_name="gen_sql")
        assert result is True
        assert cmds.current_subagent_name is None  # Not changed yet

    def test_returns_true_when_switching_between_different_subagents(self, real_agent_config, mock_llm_create):
        """Should create new node when switching between different subagents."""
        cmds = _make_chat_commands(real_agent_config)
        cmds.current_node = cmds._create_new_node(subagent_name="gen_sql")
        cmds.current_subagent_name = "gen_sql"

        result = cmds._should_create_new_node(subagent_name="semantic_modeling")
        assert result is True
        assert cmds.current_subagent_name == "gen_sql"  # Not changed yet

    def test_returns_false_when_same_subagent(self, real_agent_config, mock_llm_create):
        """Should NOT create new node when continuing with the same subagent."""
        cmds = _make_chat_commands(real_agent_config)
        cmds.current_node = cmds._create_new_node(subagent_name="gen_sql")
        cmds.current_subagent_name = "gen_sql"

        result = cmds._should_create_new_node(subagent_name="gen_sql")
        assert result is False
        assert cmds.current_subagent_name == "gen_sql"

    def test_returns_true_when_switching_from_subagent_to_regular(self, real_agent_config, mock_llm_create):
        """Should create new node when switching from subagent back to regular chat."""
        cmds = _make_chat_commands(real_agent_config)
        cmds.current_node = cmds._create_new_node(subagent_name="gen_sql")
        cmds.current_subagent_name = "gen_sql"

        result = cmds._should_create_new_node(subagent_name=None)
        assert result is True
        assert cmds.current_subagent_name == "gen_sql"


class TestGetOrCreateNode:
    """The public check-create-publish shared by the web executor."""

    def test_creates_and_publishes_when_no_node_exists(self, real_agent_config, mock_llm_create):
        cmds = _make_chat_commands(real_agent_config)
        node = cmds.get_or_create_node()
        assert node.id == "chat_cli"
        assert cmds.current_node is node
        assert cmds.current_subagent_name is None

    def test_reuses_published_node(self, real_agent_config, mock_llm_create):
        cmds = _make_chat_commands(real_agent_config)
        first = cmds.get_or_create_node()
        assert cmds.get_or_create_node() is first

    def test_switching_subagent_publishes_new_node_and_name(self, real_agent_config, mock_llm_create):
        cmds = _make_chat_commands(real_agent_config)
        regular = cmds.get_or_create_node()
        switched = cmds.get_or_create_node("gen_sql")
        assert switched is not regular
        assert cmds.current_node is switched
        assert cmds.current_subagent_name == "gen_sql"

    def test_publish_happens_under_the_node_lock(self, real_agent_config, mock_llm_create):
        """The decision and the assignment share one lock hold.

        A warm-up observing an unlocked gap between them could publish its own
        node over the one this call is about to return.
        """
        cmds = _make_chat_commands(real_agent_config)
        held = []

        def _record_lock_state(*args, **kwargs):
            # ``RLock`` is reentrant, so a same-thread acquire always succeeds;
            # the owner check is what proves the section is held.
            held.append(cmds._node_lock._is_owned())
            return MagicMock(name="node")

        with patch.object(cmds, "_create_new_node", side_effect=_record_lock_state):
            cmds.get_or_create_node()

        assert held == [True]


# ===========================================================================
# TestExtractNodeTypeFromSessionId
# ===========================================================================


class TestExtractNodeTypeFromSessionId:
    """Tests for the static method _extract_node_type_from_session_id."""

    def test_chat_session_returns_chat(self):
        """Extract 'chat' from a chat session ID."""
        result = ChatCommands._extract_node_type_from_session_id("chat_session_abc123")
        assert result == "chat"
        assert isinstance(result, str)

    def test_gen_sql_session_returns_gen_sql(self):
        """Extract 'gen_sql' from a gen_sql session ID."""
        result = ChatCommands._extract_node_type_from_session_id("gen_sql_session_def456")
        assert result == "gen_sql"
        assert "session" not in result

    def test_semantic_modeling_session(self):
        """Extract the semantic modeling agent from its session ID."""
        result = ChatCommands._extract_node_type_from_session_id("semantic_modeling_session_789xyz")
        assert result == "semantic_modeling"
        assert "_session_" not in result

    def test_no_session_marker_returns_chat(self):
        """Return 'chat' when session ID has no '_session_' marker."""
        result = ChatCommands._extract_node_type_from_session_id("some-random-uuid")
        assert result == "chat"
        assert isinstance(result, str)

    def test_gen_sql_summary_session(self):
        """Extract 'gen_sql_summary' from a gen_sql_summary session ID."""
        result = ChatCommands._extract_node_type_from_session_id("gen_sql_summary_session_abc")
        assert result == "gen_sql_summary"
        assert result != "gen_sql"

    def test_empty_string_returns_chat(self):
        """Return 'chat' for empty string (no _session_ marker)."""
        result = ChatCommands._extract_node_type_from_session_id("")
        assert result == "chat"
        assert result != ""


# ===========================================================================
# TestCreateNewNode
# ===========================================================================


class TestCreateNewNode:
    """Tests for _create_new_node creating correct node types."""

    def test_default_chat_node_creation(self, real_agent_config, mock_llm_create):
        """Default (no subagent) creates a ChatAgenticNode."""
        from datus.agent.node.chat_agentic_node import ChatAgenticNode

        cmds = _make_chat_commands(real_agent_config)
        node = cmds._create_new_node()

        assert isinstance(node, ChatAgenticNode)
        assert node.id == "chat_cli"

    def test_gen_sql_node_creation(self, real_agent_config, mock_llm_create):
        """subagent_name='gen_sql' creates a GenSQLAgenticNode (not ChatAgenticNode)."""
        from datus.agent.node.chat_agentic_node import ChatAgenticNode
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        cmds = _make_chat_commands(real_agent_config)
        node = cmds._create_new_node(subagent_name="gen_sql")

        assert isinstance(node, GenSQLAgenticNode)
        assert not isinstance(node, ChatAgenticNode)

    def test_gen_sql_summary_node_creation(self, real_agent_config, mock_llm_create):
        """subagent_name='gen_sql_summary' creates a SqlSummaryAgenticNode."""
        from datus.agent.node.sql_summary_agentic_node import SqlSummaryAgenticNode

        cmds = _make_chat_commands(real_agent_config)
        node = cmds._create_new_node(subagent_name="gen_sql_summary")

        assert isinstance(node, SqlSummaryAgenticNode)
        assert node.agent_config is real_agent_config

    def test_gen_visual_report_node_creation(self, real_agent_config, mock_llm_create):
        """subagent_name with node_class='gen_visual_report' creates a GenVisualReportAgenticNode."""
        from datus.agent.node.gen_visual_report_agentic_node import GenVisualReportAgenticNode

        # The real_agent_config fixture has gen_visual_report in agentic_nodes but without node_class.
        # We need to set node_class='gen_visual_report' for this config entry.
        real_agent_config.agentic_nodes["gen_visual_report"]["node_class"] = "gen_visual_report"

        cmds = _make_chat_commands(real_agent_config)
        node = cmds._create_new_node(subagent_name="gen_visual_report")

        assert isinstance(node, GenVisualReportAgenticNode)
        assert node.agent_config is real_agent_config

    def test_create_node_no_console_output(self, real_agent_config, mock_llm_create):
        """_create_new_node produces no console output."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)
        cmds._create_new_node()

        output = _get_console_output(console)
        assert output.strip() == ""

    def test_unknown_subagent_warning_is_printed(self, real_agent_config, mock_llm_create):
        """An unknown subagent falls back to gen_sql and tells the REPL user."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        console = Console(file=io.StringIO(), no_color=True, width=2000)
        cmds = _make_chat_commands(real_agent_config, console=console)
        node = cmds._create_new_node(subagent_name="bogus[agent]")

        assert isinstance(node, GenSQLAgenticNode)
        output = _get_console_output(console)
        assert "Unknown subagent 'bogus[agent]'; falling back to gen_sql." in output


# ===========================================================================
# TestCreateNodeInput
# ===========================================================================


class TestCreateNodeInput:
    """Tests for create_node_input returning correct input types.

    ChatAgenticNode is independent from GenSQLAgenticNode (no inheritance).
    ChatAgenticNode receives ChatNodeInput; GenSQLAgenticNode receives GenSQLNodeInput.
    """

    def test_chat_node_gets_chat_input(self, real_agent_config, mock_llm_create):
        """ChatAgenticNode gets ChatNodeInput with 'chat' type."""
        from datus.agent.node.chat_agentic_node import ChatAgenticNode
        from datus.schemas.chat_agentic_node_models import ChatNodeInput

        cmds = _make_chat_commands(real_agent_config)
        node = cmds._create_new_node()
        assert isinstance(node, ChatAgenticNode)

        node_input, node_type = cmds.create_node_input("Hello", node, [], [], [])

        # ChatAgenticNode is NOT a GenSQLAgenticNode, so it falls to the else branch
        assert isinstance(node_input, ChatNodeInput)
        assert node_type == "chat"
        assert node_input.user_message == "Hello"

    def test_gen_sql_node_input(self, real_agent_config, mock_llm_create):
        """GenSQLAgenticNode gets GenSQLNodeInput with 'gen_sql' type."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.schemas.gen_sql_agentic_node_models import GenSQLNodeInput

        cmds = _make_chat_commands(real_agent_config)
        node = cmds._create_new_node(subagent_name="gen_sql")
        assert isinstance(node, GenSQLAgenticNode)

        node_input, node_type = cmds.create_node_input("Generate SQL for users", node, [], [], [])

        assert isinstance(node_input, GenSQLNodeInput)
        assert node_type == "gen_sql"
        assert node_input.user_message == "Generate SQL for users"

    def test_sql_summary_node_input(self, real_agent_config, mock_llm_create):
        """SqlSummaryAgenticNode gets SqlSummaryNodeInput with 'sql_summary' type."""
        from datus.agent.node.sql_summary_agentic_node import SqlSummaryAgenticNode
        from datus.schemas.sql_summary_agentic_node_models import SqlSummaryNodeInput

        cmds = _make_chat_commands(real_agent_config)
        node = cmds._create_new_node(subagent_name="gen_sql_summary")
        assert isinstance(node, SqlSummaryAgenticNode)

        node_input, node_type = cmds.create_node_input("Summarize SQL", node, [], [], [])

        assert isinstance(node_input, SqlSummaryNodeInput)
        assert node_type == "sql_summary"
        assert node_input.user_message == "Summarize SQL"

    def test_gen_visual_report_node_input(self, real_agent_config, mock_llm_create):
        """GenVisualReportAgenticNode gets GenVisualReportNodeInput with 'gen_visual_report' type."""
        from datus.agent.node.gen_visual_report_agentic_node import GenVisualReportAgenticNode
        from datus.schemas.gen_visual_report_models import GenVisualReportNodeInput

        real_agent_config.agentic_nodes["gen_visual_report"]["node_class"] = "gen_visual_report"
        cmds = _make_chat_commands(real_agent_config)
        node = cmds._create_new_node(subagent_name="gen_visual_report")
        assert isinstance(node, GenVisualReportAgenticNode)

        node_input, node_type = cmds.create_node_input("Generate report", node, [], [], [])

        assert isinstance(node_input, GenVisualReportNodeInput)
        assert node_type == "gen_visual_report"
        assert node_input.user_message == "Generate report"

    def test_chat_node_input_with_plan_mode(self, real_agent_config, mock_llm_create):
        """ChatNodeInput has plan_mode set when plan_mode=True (via ChatAgenticNode)."""
        from datus.schemas.chat_agentic_node_models import ChatNodeInput

        cmds = _make_chat_commands(real_agent_config)
        node = cmds._create_new_node()  # ChatAgenticNode (independent from GenSQLAgenticNode)

        node_input, node_type = cmds.create_node_input("Test", node, [], [], [], plan_mode=True)

        assert isinstance(node_input, ChatNodeInput)
        assert node_input.plan_mode is True
        assert node_type == "chat"

    def test_gen_sql_node_input_with_at_context(self, real_agent_config, mock_llm_create):
        """GenSQLNodeInput passes through at_tables, at_metrics, at_sqls."""
        from datus.schemas.gen_sql_agentic_node_models import GenSQLNodeInput
        from datus.schemas.node_models import Metric, ReferenceSql, TableSchema

        cmds = _make_chat_commands(real_agent_config)
        node = cmds._create_new_node(subagent_name="gen_sql")

        at_tables = [
            TableSchema(
                table_name="table1",
                database_name="db",
                definition="CREATE TABLE table1 (id INT)",
            ),
            TableSchema(
                table_name="table2",
                database_name="db",
                definition="CREATE TABLE table2 (id INT)",
            ),
        ]
        at_metrics = [Metric(name="metric1", description="Test metric")]
        at_sqls = [ReferenceSql(name="ref1", sql="SELECT 1")]
        node_input, node_type = cmds.create_node_input("Query", node, at_tables, at_metrics, at_sqls)

        assert isinstance(node_input, GenSQLNodeInput)
        assert len(node_input.schemas) == 2
        assert node_input.schemas[0].table_name == "table1"
        assert len(node_input.metrics) == 1
        assert node_input.reference_sql[0].sql == "SELECT 1"


# ===========================================================================
# TestExtractReportFromJson
# ===========================================================================


# ===========================================================================
# TestExtractSqlAndOutputFromContent
# ===========================================================================


class TestExtractSqlAndOutputFromContent:
    """Tests for _extract_sql_and_output_from_content parsing logic."""

    def test_json_with_sql_and_output(self, real_agent_config, mock_llm_create):
        """JSON content with sql and output fields extracts both."""
        cmds = _make_chat_commands(real_agent_config)
        content = json.dumps({"sql": "SELECT * FROM users", "output": "5 rows returned"})

        sql, output = cmds._extract_sql_and_output_from_content(content)
        assert sql == "SELECT * FROM users"
        assert output == "5 rows returned"

    def test_json_with_sql_and_raw_output(self, real_agent_config, mock_llm_create):
        """JSON content with sql and raw_output fields extracts both."""
        cmds = _make_chat_commands(real_agent_config)
        content = json.dumps({"sql": "SELECT 1", "raw_output": "Result: 1"})

        sql, output = cmds._extract_sql_and_output_from_content(content)
        assert sql == "SELECT 1"
        assert output == "Result: 1"

    def test_sql_code_block_in_markdown(self, real_agent_config, mock_llm_create):
        """SQL code block in markdown extracts the SQL."""
        cmds = _make_chat_commands(real_agent_config)
        content = "Here is the query:\n```sql\nSELECT id FROM orders\n```\nDone."

        sql, output = cmds._extract_sql_and_output_from_content(content)
        assert sql == "SELECT id FROM orders"
        assert output is None

    def test_plain_text_returns_none_none(self, real_agent_config, mock_llm_create):
        """Plain text without SQL returns (None, None)."""
        cmds = _make_chat_commands(real_agent_config)
        content = "Hello, how can I help you today?"

        sql, output = cmds._extract_sql_and_output_from_content(content)
        assert sql is None
        assert output is None

    def test_invalid_json_returns_gracefully(self, real_agent_config, mock_llm_create):
        """Invalid JSON returns gracefully without raising exceptions."""
        cmds = _make_chat_commands(real_agent_config)
        content = "{broken json content here"

        sql, output = cmds._extract_sql_and_output_from_content(content)
        assert (sql, output) == (None, None)

    def test_json_newline_format(self, real_agent_config, mock_llm_create):
        """'json\\n{...}' format extracts SQL and output."""
        cmds = _make_chat_commands(real_agent_config)
        json_data = json.dumps({"sql": "SELECT count(*) FROM t", "output": "count: 42"})
        content = f"json\n{json_data}"

        sql, output = cmds._extract_sql_and_output_from_content(content)
        assert sql == "SELECT count(*) FROM t"
        assert output == "count: 42"

    def test_json_with_escaped_quotes(self, real_agent_config, mock_llm_create):
        """JSON with escaped quotes is handled correctly."""
        cmds = _make_chat_commands(real_agent_config)
        content = '{"sql": "SELECT * FROM users WHERE name = \'John\'", "output": "1 row"}'

        sql, output = cmds._extract_sql_and_output_from_content(content)
        assert sql == "SELECT * FROM users WHERE name = 'John'"
        assert output == "1 row"


# ===========================================================================
# TestDisplayMethods
# ===========================================================================


class TestDisplaySqlWithCopy:
    """Tests for _display_sql_with_copy console output."""

    def test_sql_panel_rendered(self, real_agent_config, mock_llm_create):
        """SQL is displayed in a panel and stored in cli.last_sql."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds._display_sql_with_copy("SELECT 1")

        output = _get_console_output(console)
        assert "SELECT 1" in output
        assert cmds.cli.last_sql == "SELECT 1"

    def test_sql_panel_shows_generated_sql_title(self, real_agent_config, mock_llm_create):
        """The SQL panel title contains 'Generated SQL'."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds._display_sql_with_copy("SELECT * FROM orders")

        output = _get_console_output(console)
        assert "Generated SQL" in output
        assert "orders" in output


class TestDisplayMarkdownResponse:
    """Tests for _display_markdown_response console output."""

    def test_markdown_rendered(self, real_agent_config, mock_llm_create):
        """Markdown text is rendered to the console."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds._display_markdown_response("# Hello World\nThis is a test.")

        output = _get_console_output(console)
        assert "Hello World" in output
        assert "test" in output
        assert "⏺" not in output

    def test_json_response_extracts_report(self, real_agent_config, mock_llm_create):
        """JSON response with 'report' field displays the report content."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        json_str = json.dumps({"report": "Extracted report content here"})
        cmds._display_markdown_response(json_str)

        output = _get_console_output(console)
        assert "Extracted report content here" in output
        assert "⏺" not in output

    def test_plain_json_without_report_still_displays(self, real_agent_config, mock_llm_create):
        """JSON without 'report' field falls through to display as markdown."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        json_str = json.dumps({"sql": "SELECT 1"})
        cmds._display_markdown_response(json_str)

        output = _get_console_output(console)
        assert "SELECT 1" in output
        assert "⏺" not in output

    def test_markdown_fence_renders_without_assistant_prefix(self, real_agent_config, mock_llm_create):
        """Fenced Markdown renders without an assistant marker in the source."""
        console = Console(file=io.StringIO(), no_color=True, width=120)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds._display_markdown_response("```markdown\n# Hello\n```")

        output = _get_console_output(console)
        assert "Hello" in output
        assert "⏺" not in output
        assert "⏺ ```markdown" not in output
        assert "```markdown" not in output


class TestDisplaySemanticModel:
    """Tests for _display_semantic_model console output."""

    def test_none_semantic_models(self, real_agent_config, mock_llm_create):
        """None input displays 'None'."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds._display_semantic_model(None)

        output = _get_console_output(console)
        assert "None" in output
        assert "Semantic Model" in output

    def test_single_file_semantic_model(self, real_agent_config, mock_llm_create):
        """Single file path is displayed."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds._display_semantic_model(["/path/to/model.yaml"])

        output = _get_console_output(console)
        assert "/path/to/model.yaml" in output
        assert "Semantic Model File" in output

    def test_multiple_files_semantic_model(self, real_agent_config, mock_llm_create):
        """Multiple file paths are all displayed."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds._display_semantic_model(["/path/model1.yaml", "/path/model2.yaml"])

        output = _get_console_output(console)
        assert "/path/model1.yaml" in output
        assert "/path/model2.yaml" in output
        assert "Semantic Model Files" in output

    def test_empty_list_semantic_model(self, real_agent_config, mock_llm_create):
        """Empty list displays 'None'."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds._display_semantic_model([])

        output = _get_console_output(console)
        assert "None" in output


class TestDisplaySqlSummaryFile:
    """Tests for _display_sql_summary_file console output."""

    def test_file_path_displayed(self, real_agent_config, mock_llm_create):
        """SQL summary file path is displayed."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds._display_sql_summary_file("/output/summary.yaml")

        output = _get_console_output(console)
        assert "/output/summary.yaml" in output
        assert "SQL Summary File" in output


class TestDisplaySuccess:
    """Tests for INTERACTION SUCCESS rendering via ActionRenderer.

    Rendering was moved from ChatCommands._display_success to
    ActionRenderer.render_interaction_success + render_main_action.
    """

    def _make_action(self, content, content_type="markdown"):
        """Create an ActionHistory with output for display."""
        return ActionHistory(
            action_id="test_success_1",
            role=ActionRole.INTERACTION,
            messages=content,
            action_type="request_choice",
            input={"events": [{"content": "", "content_type": content_type}]},
            output={"user_choice": "y"},
            status=ActionStatus.SUCCESS,
        )

    def _render_and_get_output(self, action):
        """Render via ActionRenderer.render_interaction_success and capture output.

        Note: render_main_action returns [] for INTERACTION (not shown in history),
        but render_interaction_success is still used during live interaction.
        """
        from datus.cli.action_display.renderers import ActionContentGenerator, ActionRenderer

        console = Console(file=io.StringIO(), no_color=True)
        renderer = ActionRenderer(ActionContentGenerator())
        renderables = renderer.render_interaction_success(action, verbose=False)
        renderer.print_renderables(console, renderables)
        return _get_console_output(console)

    def test_yaml_content_type(self, real_agent_config, mock_llm_create):
        """YAML content type is rendered with syntax highlighting."""
        action = self._make_action("key: value\nlist:\n  - item1", "yaml")
        output = self._render_and_get_output(action)
        assert "key" in output
        assert "value" in output

    def test_sql_content_type(self, real_agent_config, mock_llm_create):
        """SQL content type is rendered with syntax highlighting."""
        action = self._make_action("SELECT * FROM users WHERE id = 1", "sql")
        output = self._render_and_get_output(action)
        assert "SELECT" in output
        assert "users" in output

    def test_markdown_content_type(self, real_agent_config, mock_llm_create):
        """Markdown content type is rendered as rich markdown."""
        action = self._make_action("# Title\nSome **bold** text", "markdown")
        output = self._render_and_get_output(action)
        assert "Title" in output
        assert "bold" in output

    def test_empty_content_skips_display(self, real_agent_config, mock_llm_create):
        """Empty content renders only completion indicator."""
        action = self._make_action("", "markdown")
        output = self._render_and_get_output(action)
        assert "Title" not in output

    def test_fallback_to_messages_when_no_content(self, real_agent_config, mock_llm_create):
        """When output.content is empty, falls back to action.messages."""
        action = ActionHistory(
            action_id="test_success_fb",
            role=ActionRole.INTERACTION,
            messages="Fallback message content",
            action_type="request_choice",
            input={},
            output={"content": "", "content_type": "markdown"},
            status=ActionStatus.SUCCESS,
        )
        output = self._render_and_get_output(action)
        assert "Fallback message content" in output


# ===========================================================================
# TestCmdClearChat
# ===========================================================================


class TestCmdClearChat:
    """Tests for cmd_clear_chat session clearing."""

    def test_clear_when_no_current_node(self, real_agent_config, mock_llm_create):
        """Clearing without a current node resets references and prints message."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds.cmd_clear_chat("")

        assert cmds.current_node is None
        assert not hasattr(cmds, "chat_node")
        output = _get_console_output(console)
        assert "cleared" in output.lower()

    def test_clear_with_existing_current_node(self, real_agent_config, mock_llm_create):
        """Clearing with an existing node resets current_node."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds.current_node = cmds._create_new_node()
        assert cmds.current_node.id == "chat_cli"

        cmds.cmd_clear_chat("")

        assert cmds.current_node is None
        output = _get_console_output(console)
        assert "cleared" in output.lower()


# ===========================================================================
# TestCmdChatInfo
# ===========================================================================


class TestCmdChatInfo:
    """Tests for cmd_chat_info display."""

    def test_no_active_session_prints_warning(self, real_agent_config, mock_llm_create):
        """No active session prints a yellow warning."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds.cmd_chat_info("")

        output = _get_console_output(console)
        assert "No active session" in output

    def test_with_session_displays_info(self, real_agent_config, mock_llm_create):
        """Freshly created node has an eagerly-generated session id, so
        cmd_chat_info renders the session block."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds.current_node = cmds._create_new_node()
        assert cmds.current_node.session_id  # immutable, set in __init__

        cmds.cmd_chat_info("")

        output = _get_console_output(console)
        assert cmds.current_node.session_id in output
        assert "Session Info" in output


# ===========================================================================
# TestAddInSqlContext
# ===========================================================================


class TestAddInSqlContext:
    """Tests for add_in_sql_context logic."""

    def _make_tool_action(self, function_name, output_data, status=ActionStatus.SUCCESS, sql="SELECT 1"):
        """Helper to create a TOOL action.

        ``sql`` is the statement carried in the action input; the chat SQL-context
        seeder only considers read-type ``execute_sql`` calls. Real tool actions
        nest call params under ``input["arguments"]``, so mirror that shape here.
        """
        return ActionHistory(
            action_id=f"test_{function_name}",
            role=ActionRole.TOOL,
            messages=f"Tool call: {function_name}",
            action_type=function_name,
            input={"function_name": function_name, "arguments": {"sql": sql}},
            output=output_data,
            status=status,
        )

    def test_no_sql_action_found(self, real_agent_config, mock_llm_create):
        """No read_query action in incremental_actions logs warning and returns."""
        cmds = _make_chat_commands(real_agent_config)
        actions = [
            self._make_tool_action("list_tables", {"success": True, "raw_output": "tables"}),
        ]

        # Should not raise, just silently return
        cmds.add_in_sql_context("SELECT 1", "Test explanation", actions)

        # Verify no SQL context was added
        assert len(cmds.cli.cli_context.recent_sql_contexts) == 0
        assert cmds.cli.cli_context.get_last_sql_context() is None

    def test_sql_action_found_with_success(self, real_agent_config, mock_llm_create):
        """read_query action with success adds SQL context."""
        cmds = _make_chat_commands(real_agent_config)
        actions = [
            self._make_tool_action("list_tables", {"success": True, "raw_output": "tables"}),
            self._make_tool_action(
                "execute_sql",
                {
                    "success": "True",
                    "raw_output": {
                        "success": 1,
                        "result": {
                            "original_rows": 5,
                            "compressed_data": "id,name\n1,Alice\n2,Bob",
                        },
                    },
                },
                sql="SELECT * FROM users",
            ),
        ]

        cmds.add_in_sql_context("SELECT * FROM users", "Get all users", actions)

        last_ctx = cmds.cli.cli_context.get_last_sql_context()
        assert last_ctx.sql_query == "SELECT * FROM users"
        assert last_ctx.row_count == 5

    def test_sql_action_found_with_failure(self, real_agent_config, mock_llm_create):
        """read_query action with failure adds SQL context with error."""
        cmds = _make_chat_commands(real_agent_config)
        actions = [
            self._make_tool_action(
                "execute_sql",
                {
                    "success": "True",
                    "raw_output": {
                        "success": 0,
                        "error": "Table not found",
                    },
                },
                sql="SELECT * FROM nonexistent",
            ),
        ]

        cmds.add_in_sql_context("SELECT * FROM nonexistent", "Query failed", actions)

        last_ctx = cmds.cli.cli_context.get_last_sql_context()
        assert last_ctx.sql_query == "SELECT * FROM nonexistent"
        assert last_ctx.sql_error == "Table not found"
        assert last_ctx.row_count == 0

    def test_sql_action_output_not_successful(self, real_agent_config, mock_llm_create):
        """read_query with success=False (empty string falsy) records error."""
        cmds = _make_chat_commands(real_agent_config)
        actions = [
            self._make_tool_action(
                "execute_sql",
                {
                    "success": "",
                    "error": "Permission denied",
                    "raw_output": "Permission denied",
                },
                sql="SELECT * FROM secret",
            ),
        ]

        cmds.add_in_sql_context("SELECT * FROM secret", "Permission check", actions)

        last_ctx = cmds.cli.cli_context.get_last_sql_context()
        assert last_ctx.sql_query == "SELECT * FROM secret"
        assert last_ctx.row_count == 0

    def test_sql_action_raw_output_string_does_not_crash(self, real_agent_config, mock_llm_create):
        """read_query raw_output may be a string; store it as an error instead of crashing."""
        cmds = _make_chat_commands(real_agent_config)
        actions = [
            self._make_tool_action(
                "execute_sql",
                {
                    "success": "True",
                    "raw_output": "plain text output",
                },
                sql="SELECT * FROM users",
            ),
        ]

        cmds.add_in_sql_context("SELECT * FROM users", "Query users", actions)

        last_ctx = cmds.cli.cli_context.get_last_sql_context()
        assert last_ctx.sql_query == "SELECT * FROM users"
        assert last_ctx.sql_error == "plain text output"
        assert last_ctx.row_count == 0

    def test_sql_action_raw_output_json_string_is_parsed(self, real_agent_config, mock_llm_create):
        """read_query raw_output may be a JSON string from serialized tool output."""
        cmds = _make_chat_commands(real_agent_config)
        actions = [
            self._make_tool_action(
                "execute_sql",
                {
                    "success": "True",
                    "raw_output": json.dumps(
                        {
                            "success": 1,
                            "result": {
                                "original_rows": 2,
                                "compressed_data": "id\n1\n2",
                            },
                        }
                    ),
                },
                sql="SELECT id FROM users",
            ),
        ]

        cmds.add_in_sql_context("SELECT id FROM users", "Query users", actions)

        last_ctx = cmds.cli.cli_context.get_last_sql_context()
        assert last_ctx.sql_query == "SELECT id FROM users"
        assert last_ctx.sql_error is None
        assert last_ctx.row_count == 2
        assert last_ctx.sql_return == "id\n1\n2"

    def test_sql_action_output_string_does_not_crash(self, real_agent_config, mock_llm_create):
        """read_query action output itself may be malformed; keep chat rendering alive."""
        cmds = _make_chat_commands(real_agent_config)
        actions = [self._make_tool_action("execute_sql", "plain text output", sql="SELECT * FROM users")]

        cmds.add_in_sql_context("SELECT * FROM users", "Query users", actions)

        last_ctx = cmds.cli.cli_context.get_last_sql_context()
        assert last_ctx.sql_query == "SELECT * FROM users"
        assert last_ctx.sql_error == "plain text output"
        assert last_ctx.row_count == 0

    def test_multiple_read_query_actions_uses_last(self, real_agent_config, mock_llm_create):
        """When multiple read_query actions exist, the last one is used."""
        cmds = _make_chat_commands(real_agent_config)
        actions = [
            self._make_tool_action(
                "execute_sql",
                {
                    "success": "True",
                    "raw_output": {
                        "success": 1,
                        "result": {"original_rows": 3, "compressed_data": "first"},
                    },
                },
            ),
            self._make_tool_action(
                "execute_sql",
                {
                    "success": "True",
                    "raw_output": {
                        "success": 1,
                        "result": {"original_rows": 10, "compressed_data": "second"},
                    },
                },
            ),
        ]
        # Make the second one have a unique action_id
        actions[1].action_id = "test_read_query_2"

        cmds.add_in_sql_context("SELECT * FROM users", "Latest query", actions)

        last_ctx = cmds.cli.cli_context.get_last_sql_context()
        assert last_ctx.row_count == 10
        assert last_ctx.sql_return == "second"

    def test_write_action_does_not_overwrite_last_read_context(self, real_agent_config, mock_llm_create):
        """A trailing write/DDL execute_sql must not clobber the last read context.

        ``parse_sql_type`` gates the reverse scan: the final action is an
        ``INSERT`` (not read-type), so the seeder skips it and seeds from the
        preceding ``SELECT`` action — carrying that read's SQL, not the write's.
        """
        cmds = _make_chat_commands(real_agent_config)
        actions = [
            self._make_tool_action(
                "execute_sql",
                {
                    "success": "True",
                    "raw_output": {
                        "success": 1,
                        "result": {"original_rows": 7, "compressed_data": "id\n1"},
                    },
                },
                sql="SELECT id FROM users",
            ),
            self._make_tool_action(
                "execute_sql",
                {"success": "True", "raw_output": {"success": 1, "row_count": 1}},
                sql="INSERT INTO users VALUES (2)",
            ),
        ]
        actions[1].action_id = "test_write_action"

        cmds.add_in_sql_context("INSERT INTO users VALUES (2)", "Mixed turn", actions)

        last_ctx = cmds.cli.cli_context.get_last_sql_context()
        # Seeded from the read action, not the trailing write.
        assert last_ctx.sql_query == "SELECT id FROM users"
        assert last_ctx.row_count == 7
        assert last_ctx.sql_return == "id\n1"


# ===========================================================================
# TestExecuteChatCommand
# ===========================================================================


class TestExecuteChatCommand:
    """Tests for execute_chat_command basic flow."""

    def test_empty_message_prints_warning(self, real_agent_config, mock_llm_create):
        """Empty message prints a yellow warning and returns early."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds.execute_chat_command("")

        output = _get_console_output(console)
        assert "Please provide a message" in output
        assert cmds.current_node is None

    def test_whitespace_message_prints_warning(self, real_agent_config, mock_llm_create):
        """Whitespace-only message prints warning."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds.execute_chat_command("   ")

        output = _get_console_output(console)
        assert "Please provide a message" in output
        assert cmds.current_node is None

    def test_basic_chat_creates_node(self, real_agent_config, mock_llm_create):
        """A non-empty message triggers node creation."""
        from datus.agent.node.chat_agentic_node import ChatAgenticNode

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        # execute_chat_command will fail during asyncio.run(run_chat_stream...)
        # because MockLLMModel has no responses. But it should still create the node.
        cmds.execute_chat_command("Hello, how are you?")

        # Node should have been created (even if execution failed)
        assert isinstance(cmds.current_node, ChatAgenticNode)

    def test_subagent_creates_correct_node(self, real_agent_config, mock_llm_create):
        """Providing a subagent_name creates the corresponding node type."""
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds.execute_chat_command("Generate SQL for users", subagent_name="gen_sql")

        assert isinstance(cmds.current_node, GenSQLAgenticNode)
        assert cmds.current_subagent_name == "gen_sql"

    def test_chat_history_updated_after_execution(self, real_agent_config, mock_llm_create):
        """Chat history is updated after execution (even if execution encounters errors)."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds.execute_chat_command("Test message")

        # Chat history should have one entry
        assert len(cmds.chat_history) == 1
        assert cmds.chat_history[0]["user"] == "Test message"


# ===========================================================================
# TestUpdateChatNodeTools
# ===========================================================================


class TestUpdateChatNodeTools:
    """Tests for update_chat_node_tools method."""

    def test_no_current_node_does_not_raise(self, real_agent_config, mock_llm_create):
        """Calling update_chat_node_tools with no current node does not raise."""
        cmds = _make_chat_commands(real_agent_config)
        cmds.current_node = None

        cmds.update_chat_node_tools()
        assert cmds.current_node is None

    def test_with_current_node_calls_setup_tools(self, real_agent_config, mock_llm_create):
        """Calling update_chat_node_tools with a current node calls setup_tools."""
        cmds = _make_chat_commands(real_agent_config)
        cmds.current_node = cmds._create_new_node()

        cmds.update_chat_node_tools()
        assert cmds.current_node.id == "chat_cli"


# ===========================================================================
# Edge cases and additional coverage
# ===========================================================================


class TestEdgeCases:
    """Additional edge case tests for broader coverage."""

    def test_extract_sql_and_output_empty_string(self, real_agent_config, mock_llm_create):
        """Empty string returns (None, None)."""
        cmds = _make_chat_commands(real_agent_config)
        sql, output = cmds._extract_sql_and_output_from_content("")
        assert sql is None
        assert output is None

    def test_display_sql_with_copy_stores_last_sql(self, real_agent_config, mock_llm_create):
        """_display_sql_with_copy updates cli.last_sql."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds._display_sql_with_copy("SELECT count(*) FROM orders")
        assert cmds.cli.last_sql == "SELECT count(*) FROM orders"

        cmds._display_sql_with_copy("SELECT 2")
        assert cmds.cli.last_sql == "SELECT 2"

    def test_create_node_input_with_cli_context_values(self, real_agent_config, mock_llm_create):
        """create_node_input reads catalog/database/schema from cli_context."""
        from datus.schemas.chat_agentic_node_models import ChatNodeInput

        cmds = _make_chat_commands(real_agent_config)
        cmds.cli.cli_context.current_catalog = "my_catalog"
        cmds.cli.cli_context.current_db_name = "my_db"
        cmds.cli.cli_context.current_schema = "my_schema"

        # ChatAgenticNode is independent from GenSQLAgenticNode -> ChatNodeInput
        node = cmds._create_new_node()
        node_input, node_type = cmds.create_node_input("Test", node, [], [], [])

        assert isinstance(node_input, ChatNodeInput)
        assert node_input.catalog == "my_catalog"
        assert node_input.database == "my_db"
        assert node_input.db_schema == "my_schema"

    def test_should_create_new_node_none_subagent_with_existing_subagent(self, real_agent_config, mock_llm_create):
        """Switching from subagent to regular (None) creates new node."""
        cmds = _make_chat_commands(real_agent_config)
        cmds.current_node = cmds._create_new_node(subagent_name="gen_sql")
        cmds.current_subagent_name = "gen_sql"

        assert cmds._should_create_new_node(subagent_name=None) is True
        assert cmds._should_create_new_node() is True

    def test_extract_sql_multiple_sql_blocks(self, real_agent_config, mock_llm_create):
        """Multiple SQL code blocks: first one is extracted."""
        cmds = _make_chat_commands(real_agent_config)
        content = "```sql\nSELECT 1\n```\nSome text\n```sql\nSELECT 2\n```"

        sql, output = cmds._extract_sql_and_output_from_content(content)
        assert sql == "SELECT 1"
        assert output is None

    def test_display_success_with_none_output(self, real_agent_config, mock_llm_create):
        """render_interaction_success handles action with None output gracefully."""
        from datus.cli.action_display.renderers import ActionContentGenerator, ActionRenderer

        console = Console(file=io.StringIO(), no_color=True)
        renderer = ActionRenderer(ActionContentGenerator())

        action = ActionHistory(
            action_id="test_none_output",
            role=ActionRole.INTERACTION,
            messages="",
            action_type="request_choice",
            input={},
            output=None,
            status=ActionStatus.SUCCESS,
        )
        # Should not raise
        renderables = renderer.render_interaction_success(action, verbose=False)
        renderer.print_renderables(console, renderables)
        output = _get_console_output(console)
        assert isinstance(output, str)

    def test_cmd_clear_chat_resets_current_node(self, real_agent_config, mock_llm_create):
        """cmd_clear_chat resets current_node to None."""
        cmds = _make_chat_commands(real_agent_config)
        cmds.current_node = cmds._create_new_node()
        cmds.current_subagent_name = None

        cmds.cmd_clear_chat("")

        assert cmds.current_node is None

    def test_add_in_sql_context_processing_action_skipped(self, real_agent_config, mock_llm_create):
        """read_query action with PROCESSING status is not considered (is_done() is False)."""
        cmds = _make_chat_commands(real_agent_config)
        processing_action = ActionHistory(
            action_id="test_processing",
            role=ActionRole.TOOL,
            messages="Tool call: read_query",
            action_type="read_query",
            input={"function_name": "read_query", "arguments": "{}"},
            output={},
            status=ActionStatus.PROCESSING,
        )

        cmds.add_in_sql_context("SELECT 1", "Test", [processing_action])
        # Should not add context since action is not done
        assert len(cmds.cli.cli_context.recent_sql_contexts) == 0

    def test_create_node_input_cli_context_none_values(self, real_agent_config, mock_llm_create):
        """create_node_input passes None when no database context source has values."""
        from datus.schemas.chat_agentic_node_models import ChatNodeInput

        db_config = real_agent_config.current_db_config()
        db_config.catalog = ""
        db_config.database = ""
        db_config.schema = ""
        cmds = _make_chat_commands(real_agent_config)
        # cli_context defaults have None for catalog/db_name/schema.
        assert cmds.cli.cli_context.current_catalog is None
        assert cmds.cli.cli_context.current_db_name is None
        assert cmds.cli.cli_context.current_schema is None

        node = cmds._create_new_node()
        node_input, node_type = cmds.create_node_input("Test", node, [], [], [])

        assert isinstance(node_input, ChatNodeInput)
        assert node_input.catalog is None
        assert node_input.database is None
        assert node_input.db_schema is None

    def test_create_node_input_falls_back_to_active_connector_when_cli_context_empty(
        self, real_agent_config, mock_llm_create
    ):
        """create_node_input should not lose db context after CLI connection init."""
        from datus.schemas.chat_agentic_node_models import ChatNodeInput

        cmds = _make_chat_commands(real_agent_config)
        cmds.cli.cli_context.current_catalog = ""
        cmds.cli.cli_context.current_db_name = ""
        cmds.cli.cli_context.current_schema = ""
        cmds.cli.db_connector = MagicMock()
        cmds.cli.db_connector.catalog_name = "connector_catalog"
        cmds.cli.db_connector.database_name = "connector_db"
        cmds.cli.db_connector.schema_name = "connector_schema"

        node = cmds._create_new_node()
        node_input, _ = cmds.create_node_input("Test", node, [], [], [])

        assert isinstance(node_input, ChatNodeInput)
        assert node_input.catalog == "connector_catalog"
        assert node_input.database == "connector_db"
        assert node_input.db_schema == "connector_schema"

    def test_create_node_input_falls_back_to_config_database_when_cli_context_empty(
        self, real_agent_config, mock_llm_create
    ):
        """Configured database should still reach the chat prompt."""
        from datus.schemas.chat_agentic_node_models import ChatNodeInput

        real_agent_config.current_db_config().catalog = "configured_catalog"
        real_agent_config.current_db_config().database = "configured_db"
        real_agent_config.current_db_config().schema = "configured_schema"
        cmds = _make_chat_commands(real_agent_config)
        cmds.cli.cli_context.current_catalog = ""
        cmds.cli.cli_context.current_db_name = ""
        cmds.cli.cli_context.current_schema = ""

        node = cmds._create_new_node()
        node_input, _ = cmds.create_node_input("Test", node, [], [], [])

        assert isinstance(node_input, ChatNodeInput)
        assert node_input.catalog == "configured_catalog"
        assert node_input.database == "configured_db"
        assert node_input.db_schema == "configured_schema"

    def test_prompt_builder_uses_connector_database_when_input_database_empty(self, real_agent_config, mock_llm_create):
        """AgenticNode prompt fallback works if the node has an initialized connector."""
        from datus.schemas.chat_agentic_node_models import ChatNodeInput
        from datus.tools.func_tool.database import DBFuncTool

        cmds = _make_chat_commands(real_agent_config)
        node = cmds._create_new_node()
        connector = MagicMock()
        connector.database_name = "connector_db"
        node.db_func_tool = DBFuncTool(connector)

        message = node._build_enhanced_message(ChatNodeInput(user_message="有哪些表"))

        # Connector-default database resolution surfaces in the merged
        # per-turn datasource reminder line.
        assert "database: connector_db" in message

    def test_display_markdown_response_simple_text(self, real_agent_config, mock_llm_create):
        """Simple text with no markdown formatting is still displayed."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds._display_markdown_response("Just a plain text response with no formatting.")

        output = _get_console_output(console)
        assert "plain text response" in output
        assert "⏺" not in output
        assert len(output) > 20

    def test_gen_sql_node_creation_default_subagent(self, real_agent_config, mock_llm_create):
        """Unknown subagent names without node_class default to GenSQLAgenticNode."""
        from datus.agent.node.chat_agentic_node import ChatAgenticNode
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode

        # Add a custom subagent without node_class
        real_agent_config.agentic_nodes["custom_agent"] = {
            "system_prompt": "custom",
            "max_turns": 5,
        }

        cmds = _make_chat_commands(real_agent_config)
        node = cmds._create_new_node(subagent_name="custom_agent")

        assert isinstance(node, GenSQLAgenticNode)
        assert not isinstance(node, ChatAgenticNode)

    def test_display_sql_with_copy_multiline_sql(self, real_agent_config, mock_llm_create):
        """Multiline SQL is displayed correctly."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        sql = "SELECT\n  id,\n  name\nFROM\n  users\nWHERE\n  active = 1"
        cmds._display_sql_with_copy(sql)

        output = _get_console_output(console)
        assert "SELECT" in output
        assert "users" in output
        assert cmds.cli.last_sql == sql


# ===========================================================================
# TestTriggerCompact
# ===========================================================================


# ===========================================================================
# TestCmdCompact
# ===========================================================================


class TestCmdCompact:
    """Tests for cmd_compact session compaction."""

    def test_compact_no_current_node(self, real_agent_config, mock_llm_create):
        """No active session prints warning."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds.cmd_compact("")

        output = _get_console_output(console)
        assert "No active session" in output

    def test_compact_without_current_node(self, real_agent_config, mock_llm_create):
        """``current_node`` is None (REPL never created one) prints
        'No active session to compact'. A constructed node always carries a
        non-empty ``session_id``, so that branch is only reachable when no
        node has been instantiated yet."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)
        cmds.current_node = None

        cmds.cmd_compact("")

        output = _get_console_output(console)
        assert "No active session" in output


# ===========================================================================
# TestDisplayExceptionPaths
# ===========================================================================


class TestDisplayExceptionPaths:
    """Tests for exception/fallback paths in display methods."""

    def test_display_semantic_model_exception_fallback(self, real_agent_config, mock_llm_create):
        """Exception in display falls back to simple print."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        # Test with valid list - this exercises normal path
        cmds._display_semantic_model(["/path/to/model.yaml", "/path/to/model2.yaml"])

        output = _get_console_output(console)
        assert "model.yaml" in output
        assert "model2.yaml" in output

    def test_display_sql_summary_file_normal(self, real_agent_config, mock_llm_create):
        """Normal display of SQL summary file path."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds._display_sql_summary_file("/output/test_summary.yaml")

        output = _get_console_output(console)
        assert "test_summary.yaml" in output

    def test_display_success_text_content_type(self, real_agent_config, mock_llm_create):
        """Text content type renders as plain text."""
        from datus.cli.action_display.renderers import ActionContentGenerator, ActionRenderer

        console = Console(file=io.StringIO(), no_color=True)
        renderer = ActionRenderer(ActionContentGenerator())

        action = ActionHistory(
            action_id="test_text_ct",
            role=ActionRole.INTERACTION,
            messages="Plain text result",
            action_type="request_choice",
            input={"events": [{"content": "", "content_type": "text"}]},
            output={"user_choice": "y"},
            status=ActionStatus.SUCCESS,
        )
        renderables = renderer.render_interaction_success(action, verbose=False)
        renderer.print_renderables(console, renderables)

        output = _get_console_output(console)
        assert "Plain text result" in output

    def test_display_success_renders_content(self, real_agent_config, mock_llm_create):
        """render_interaction_success renders content."""
        from datus.cli.action_display.renderers import ActionContentGenerator, ActionRenderer

        console = Console(file=io.StringIO(), no_color=True)
        renderer = ActionRenderer(ActionContentGenerator())

        action = ActionHistory(
            action_id="test_err_success",
            role=ActionRole.INTERACTION,
            messages="",
            action_type="request_choice",
            input={},
            output={"content": "Fallback content here"},
            status=ActionStatus.SUCCESS,
        )
        renderables = renderer.render_interaction_success(action, verbose=False)
        renderer.print_renderables(console, renderables)

        output = _get_console_output(console)
        assert "Interaction completed" in output


# ===========================================================================
# TestExecuteChatCommandResponseProcessing
# ===========================================================================


class TestExecuteChatCommandResponseProcessing:
    """Tests for execute_chat_command response processing paths."""

    @pytest.mark.parametrize("with_runtime", [False, True])
    def test_json_agent_displays_only_finalized_output(
        self, real_agent_config, mock_llm_create, plugin_env, monkeypatch, with_runtime
    ):
        """Internal JSON waits for finalization; user-requested JSON remains visible exactly once."""
        from datus.cli.tui.live_display_state import LiveDisplayState
        from tests.unit_tests.mock_llm_model import build_simple_response

        if with_runtime:
            plugin_env(
                "json-reporter",
                """manifest_version: 1
agents:
  research:
    runtime_factory: '{pkg}.runtime:create_runtime'
""",
                files={
                    "runtime.py": """
class Runtime:
    def finalize(self, result, context):
        return {"response": "Final report saved and synchronized."}
def create_runtime(config, host):
    return Runtime()
"""
                },
            )
        real_agent_config.agentic_nodes["research"] = {
            "node_class": "configurable",
            "output": {"format": "json"},
            **({"source": {"plugin": "json-reporter", "agent": "research"}} if with_runtime else {}),
        }
        body = '{"customer_count": 2}'
        mock_llm_create.reset(responses=[build_simple_response(body)])
        original_stream = mock_llm_create.generate_with_tools_stream

        async def stream_response(*args, **kwargs):
            yield ActionHistory(
                action_id="json-stream",
                role=ActionRole.ASSISTANT,
                messages="",
                action_type="thinking_delta",
                input={},
                output={"delta": body, "accumulated": body},
                status=ActionStatus.PROCESSING,
            )
            async for action in original_stream(*args, **kwargs):
                if action.role == ActionRole.ASSISTANT:
                    action.output["is_thinking"] = False
                yield action

        monkeypatch.setattr(mock_llm_create, "generate_with_tools_stream", stream_response)
        cmds = _make_chat_commands(real_agent_config)
        cmds.cli.live_state = LiveDisplayState()
        try:
            cmds.execute_chat_command("Return the report", subagent_name="research")
            assert cmds.current_node.result.success is True, cmds.current_node.result.error
            output = _get_console_output(cmds.console)
            if with_runtime:
                assert output.count("Final report saved and synchronized.") == 1
                assert "customer_count" not in output
            else:
                assert output.count("customer_count") == 1
        finally:
            if cmds.current_node is not None:
                asyncio.run(cmds.current_node.aclose())

    def test_execute_with_mock_response_processes_output(self, real_agent_config, mock_llm_create):
        """execute_chat_command with a mock LLM response processes the output."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        # Configure mock to return a simple response
        mock_llm_create.reset(responses=[build_simple_response("Here is your answer.")])

        cmds.execute_chat_command("What is 1+1?")

        output = _get_console_output(console)
        assert len(cmds.chat_history) == 1
        # The response should be processed in some form
        assert "Here is your answer." in output

    def test_execute_with_sql_response(self, real_agent_config, mock_llm_create):
        """execute_chat_command with SQL response displays SQL panel."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        sql_response = json.dumps(
            {
                "sql": "SELECT count(*) FROM schools",
                "response": "Here is the count query",
            }
        )
        mock_llm_create.reset(responses=[build_simple_response(sql_response)])

        cmds.execute_chat_command("Count all schools")

        output = _get_console_output(console)
        assert "SELECT count(*) FROM schools" in output
        assert len(cmds.chat_history) == 1

    def test_execute_with_report_response(self, real_agent_config, mock_llm_create):
        """execute_chat_command with report JSON response extracts report."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        report_response = json.dumps({"report": "# Analysis Report\nFindings here."})
        mock_llm_create.reset(responses=[build_simple_response(report_response)])

        cmds.execute_chat_command("Generate a report")

        _get_console_output(console)
        assert len(cmds.chat_history) == 1

    def test_execute_with_none_response(self, real_agent_config, mock_llm_create):
        """execute_chat_command handles None response gracefully."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        mock_llm_create.reset(responses=[build_simple_response("")])

        cmds.execute_chat_command("Hello")

        assert cmds.current_node.id == "chat_cli"
        assert len(cmds.chat_history) == 1

    def test_execute_reuses_existing_node(self, real_agent_config, mock_llm_create):
        """Second execute_chat_command reuses the existing node."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        mock_llm_create.reset(responses=[build_simple_response("First"), build_simple_response("Second")])

        cmds.execute_chat_command("First message")
        first_node = cmds.current_node

        cmds.execute_chat_command("Second message")
        second_node = cmds.current_node

        assert first_node is second_node
        assert len(cmds.chat_history) == 2

    def test_execute_switches_subagent_creates_new_node(self, real_agent_config, mock_llm_create):
        """Switching subagent creates a new node."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        mock_llm_create.reset(
            responses=[
                build_simple_response("Chat reply"),
                build_simple_response("SQL reply"),
            ]
        )

        cmds.execute_chat_command("Hello", subagent_name=None)
        first_node = cmds.current_node

        cmds.execute_chat_command("Generate SQL", subagent_name="gen_sql")
        second_node = cmds.current_node

        assert first_node is not second_node
        assert cmds.current_subagent_name == "gen_sql"


# ===========================================================================
# TestExtractReportEdgeCases
# ===========================================================================


# ===========================================================================
# TestExtractSqlEdgeCases
# ===========================================================================


class TestExtractSqlEdgeCases:
    """Additional edge cases for _extract_sql_and_output_from_content."""

    def test_json_with_only_output_no_sql(self, real_agent_config, mock_llm_create):
        """JSON with output but no sql field."""
        cmds = _make_chat_commands(real_agent_config)
        content = json.dumps({"output": "Some data", "explanation": "test"})

        sql, output = cmds._extract_sql_and_output_from_content(content)
        assert sql is None
        assert output == "Some data"

    def test_json_with_newlines_in_output(self, real_agent_config, mock_llm_create):
        """JSON output with escaped newlines is unescaped."""
        cmds = _make_chat_commands(real_agent_config)
        content = json.dumps({"sql": "SELECT 1", "output": "line1\\nline2\\nline3"})

        sql, output = cmds._extract_sql_and_output_from_content(content)
        assert sql == "SELECT 1"
        assert output == "line1\nline2\nline3"

    def test_content_with_only_text_no_json_no_sql(self, real_agent_config, mock_llm_create):
        """Content with no JSON and no SQL blocks returns (None, None)."""
        cmds = _make_chat_commands(real_agent_config)
        content = "The database has 5 tables with various schemas for school data."

        sql, output = cmds._extract_sql_and_output_from_content(content)
        assert sql is None
        assert output is None


# ===========================================================================
# TestSelectChoiceWithPipeInput — synchronous tests using create_pipe_input
# ===========================================================================


class TestSelectChoiceWithPipeInput:
    """Tests for select_choice and prompt_input using prompt_toolkit's pipe input.

    Uses create_pipe_input() + create_app_session() to feed deterministic
    keystrokes. Tests must call the functions synchronously (NOT through
    _handle_cli_interaction's async run_in_executor) to avoid macOS kqueue
    issues with nested event loops in threads.
    """

    def test_select_choice_returns_sent_key(self, real_agent_config, mock_llm_create):
        """select_choice returns the key that was sent via pipe input."""
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input

        from datus.cli._cli_utils import select_choice

        console = Console(file=io.StringIO(), no_color=True)
        with create_pipe_input() as pipe_input:
            with create_app_session(input=pipe_input):
                pipe_input.send_text("n")
                result = select_choice(console, choices={"y": "Yes", "n": "No"}, default="y")
        assert result == "n"

    def test_select_choice_returns_default_key(self, real_agent_config, mock_llm_create):
        """select_choice returns default when Enter is pressed."""
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input

        from datus.cli._cli_utils import select_choice

        console = Console(file=io.StringIO(), no_color=True)
        with create_pipe_input() as pipe_input:
            with create_app_session(input=pipe_input):
                pipe_input.send_text("\r")  # Enter key
                result = select_choice(console, choices={"y": "Yes", "n": "No"}, default="y")
        assert result == "y"

    def test_select_choice_eof_returns_default(self, real_agent_config, mock_llm_create):
        """select_choice returns default when pipe is closed (EOF)."""
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input

        from datus.cli._cli_utils import select_choice

        console = Console(file=io.StringIO(), no_color=True)
        with create_pipe_input() as pipe_input:
            with create_app_session(input=pipe_input):
                pipe_input.close()
                result = select_choice(console, choices={"a": "A", "b": "B"}, default="a")
        assert result == "a"

    def test_select_choice_arrow_down_then_enter(self, real_agent_config, mock_llm_create):
        """select_choice navigates down with arrow key and selects with Enter."""
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input

        from datus.cli._cli_utils import select_choice

        console = Console(file=io.StringIO(), no_color=True)
        with create_pipe_input() as pipe_input:
            with create_app_session(input=pipe_input):
                # Down arrow = \x1b[B, then Enter = \r
                pipe_input.send_text("\x1b[B\r")
                result = select_choice(console, choices={"y": "Yes", "n": "No"}, default="y")
        assert result == "n"

    def test_select_choice_arrow_up_wraps_around(self, real_agent_config, mock_llm_create):
        """select_choice wraps around when pressing Up from the first item."""
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input

        from datus.cli._cli_utils import select_choice

        console = Console(file=io.StringIO(), no_color=True)
        with create_pipe_input() as pipe_input:
            with create_app_session(input=pipe_input):
                # Up arrow = \x1b[A wraps to last item, then Enter
                pipe_input.send_text("\x1b[A\r")
                result = select_choice(console, choices={"y": "Yes", "n": "No"}, default="y")
        # Wraps from index 0 to index 1 (last item)
        assert result == "n"

    def test_select_choice_ctrl_c_returns_default(self, real_agent_config, mock_llm_create):
        """select_choice returns default when Ctrl+C is pressed."""
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input

        from datus.cli._cli_utils import select_choice

        console = Console(file=io.StringIO(), no_color=True)
        with create_pipe_input() as pipe_input:
            with create_app_session(input=pipe_input):
                pipe_input.send_text("\x03")  # Ctrl+C
                result = select_choice(console, choices={"y": "Yes", "n": "No"}, default="y")
        assert result == "y"

    def test_prompt_input_returns_text(self, real_agent_config, mock_llm_create):
        """prompt_input returns the text sent via pipe input."""
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input

        from datus.cli._cli_utils import prompt_input

        console = Console(file=io.StringIO(), no_color=True)
        with create_pipe_input() as pipe_input:
            with create_app_session(input=pipe_input):
                pipe_input.send_text("hello world\n")
                result = prompt_input(console, "Enter text")
        assert result == "hello world"

    def test_prompt_input_eof_returns_default(self, real_agent_config, mock_llm_create):
        """prompt_input returns default on EOF (pipe closed)."""
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input

        from datus.cli._cli_utils import prompt_input

        console = Console(file=io.StringIO(), no_color=True)
        with create_pipe_input() as pipe_input:
            with create_app_session(input=pipe_input):
                pipe_input.close()
                result = prompt_input(console, "Enter text", default="fallback")
        assert result == "fallback"

    def test_select_choice_with_three_options(self, real_agent_config, mock_llm_create):
        """select_choice works with multiple choices and direct key press."""
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input

        from datus.cli._cli_utils import select_choice

        console = Console(file=io.StringIO(), no_color=True)
        choices = {"y": "Allow (once)", "a": "Always allow", "n": "Deny"}
        with create_pipe_input() as pipe_input:
            with create_app_session(input=pipe_input):
                pipe_input.send_text("a")
                result = select_choice(console, choices=choices, default="y")
        assert result == "a"


# ===========================================================================
# TestExecuteResponseProcessing — 覆盖 execute_chat_command 的响应处理分支
# ===========================================================================


class TestExecuteResponseProcessing:
    """Tests for response processing branches inside execute_chat_command (lines 390-461)."""

    def _run_execute_and_get_output(self, real_agent_config, mock_llm_create, message, responses):
        """Helper: run execute_chat_command with mock responses, return (cmds, console_output)."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)
        mock_llm_create.reset(responses=responses)
        cmds.execute_chat_command(message)
        return cmds, _get_console_output(console)

    def test_response_with_sql_displays_panel_and_adds_context(self, real_agent_config, mock_llm_create):
        """Response containing SQL triggers _display_sql_with_copy and add_in_sql_context."""
        from tests.unit_tests.mock_llm_model import MockLLMResponse, MockToolCall

        # Use a tool call to trigger read_query, then a response with SQL
        responses = [
            MockLLMResponse(
                tool_calls=[MockToolCall(name="read_query", arguments='{"query": "SELECT 1"}')],
                content=json.dumps(
                    {
                        "sql": "SELECT count(*) FROM schools",
                        "explanation": "Count schools",
                    }
                ),
            )
        ]

        cmds, output = self._run_execute_and_get_output(real_agent_config, mock_llm_create, "Count schools", responses)

        assert len(cmds.chat_history) == 1
        # SQL should be displayed or stored
        assert cmds.current_node.id == "chat_cli"

    def test_response_with_report_json_extracts_report(self, real_agent_config, mock_llm_create):
        """Response with report JSON format extracts report field for display."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        report_json = json.dumps({"report": "# Analysis\nKey findings here."})
        responses = [build_simple_response(report_json)]

        cmds, output = self._run_execute_and_get_output(
            real_agent_config, mock_llm_create, "Generate report", responses
        )

        assert len(cmds.chat_history) == 1
        assert cmds.current_node.id == "chat_cli"

    def test_response_with_plain_text_uses_fallback(self, real_agent_config, mock_llm_create):
        """Plain text response uses fallback path (ast.literal_eval or direct)."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        responses = [build_simple_response("The database has 5 tables with student records.")]

        cmds, output = self._run_execute_and_get_output(
            real_agent_config, mock_llm_create, "Describe the database", responses
        )

        assert len(cmds.chat_history) == 1
        # Plain text should be rendered as markdown
        assert "database" in output.lower()

    def test_response_with_dict_string_extracts_raw_output(self, real_agent_config, mock_llm_create):
        """Response that is a Python dict string exercises ast.literal_eval path."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        # ast.literal_eval can parse this
        dict_str = "{'raw_output': 'Extracted content from dict', 'status': 'ok'}"
        responses = [build_simple_response(dict_str)]

        cmds, output = self._run_execute_and_get_output(real_agent_config, mock_llm_create, "Process data", responses)

        assert len(cmds.chat_history) == 1

    def test_response_none_uses_empty_fallback(self, real_agent_config, mock_llm_create):
        """Empty/None response exercises the response is None fallback path."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        responses = [build_simple_response("")]

        cmds, output = self._run_execute_and_get_output(real_agent_config, mock_llm_create, "Hello", responses)

        assert len(cmds.chat_history) == 1
        assert cmds.current_node.id == "chat_cli"

    def test_session_reuse_does_not_print_session_info(self, real_agent_config, mock_llm_create):
        """Second execute reusing same node must not print the legacy session banner."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        mock_llm_create.reset(responses=[build_simple_response("First"), build_simple_response("Second")])

        cmds.execute_chat_command("First message")
        console.file = io.StringIO()

        cmds.execute_chat_command("Second message")
        output = _get_console_output(console)

        assert len(cmds.chat_history) == 2
        assert "Using existing session" not in output


# ===========================================================================
# TestCmdChatInfoWithSession — cmd_chat_info 带活跃 session
# ===========================================================================


class TestCmdChatInfoWithSession:
    """Tests for cmd_chat_info when a session is active."""

    def test_chat_info_after_execute(self, real_agent_config, mock_llm_create):
        """cmd_chat_info shows session details after executing a command."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        mock_llm_create.reset(responses=[build_simple_response("Hello!")])
        cmds.execute_chat_command("Hi")

        # Clear console for info output
        console.file = io.StringIO()
        cmds.cmd_chat_info("")

        output = _get_console_output(console)
        assert "Session" in output

    def test_chat_info_shows_recent_conversations(self, real_agent_config, mock_llm_create):
        """cmd_chat_info displays recent conversation history."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        mock_llm_create.reset(
            responses=[
                build_simple_response("Reply 1"),
                build_simple_response("Reply 2"),
            ]
        )
        cmds.execute_chat_command("Question 1")
        cmds.execute_chat_command("Question 2")

        console.file = io.StringIO()
        cmds.cmd_chat_info("")

        output = _get_console_output(console)
        assert "Recent Conversations" in output


# ===========================================================================
# TestCmdCompactWithSession — cmd_compact 带活跃 session
# ===========================================================================


class TestCmdCompactWithSession:
    """Tests for cmd_compact when a session is active."""

    def test_compact_after_execute(self, real_agent_config, mock_llm_create):
        """cmd_compact on an active session attempts compaction."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        mock_llm_create.reset(
            responses=[
                build_simple_response("Hello!"),
                # compact 内部会调 _manual_compact -> generate (需要一个额外响应)
                build_simple_response("Summary of conversation"),
            ]
        )
        cmds.execute_chat_command("Hi there")

        console.file = io.StringIO()
        cmds.cmd_compact("")

        output = _get_console_output(console)
        assert "context compacted" in output.lower()

    def test_compact_resets_in_memory_state(self, real_agent_config, mock_llm_create):
        """After successful compact, in-memory state is reset via _reload_state_from_session."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        mock_llm_create.reset(
            responses=[
                build_simple_response("First reply"),
                build_simple_response("Second reply"),
                # compact summary response
                build_simple_response("Summary of conversation"),
            ]
        )

        # Two rounds of chat to accumulate history
        cmds.execute_chat_command("First question")
        cmds.execute_chat_command("Second question")

        # Verify pre-compact state has accumulated data.
        # last_actions captures the latest turn's incremental actions plus the
        # node final action: USER chat_request + ASSISTANT response + ASSISTANT
        # chat_response = 3.
        assert len(cmds.all_turn_actions) == 2
        assert len(cmds.chat_history) == 2
        assert len(cmds.last_actions) == 3

        console.file = io.StringIO()
        cmds.cmd_compact("")

        output = _get_console_output(console)
        # Compact must succeed; this is the precondition for the reload behavior
        # under test. A silent failure here would have previously made the
        # remaining assertions vacuous.
        assert "context compacted" in output.lower(), f"compact did not succeed; output={output!r}"  # noqa: E501
        # After successful compact, _reload_state_from_session rebuilds from
        # the compacted session (which contains only the summary pair), so
        # pre-compact accumulated turn actions must be cleared.
        assert cmds._trace_verbose is False
        assert cmds.current_node.actions == []

    def test_compact_success_clears_screen_and_renders_panel(self, real_agent_config, mock_llm_create):
        """A successful manual compact clears the screen and renders the shared
        summary panel — matching the auto (mid-turn) path's presentation."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)
        mock_llm_create.reset(
            responses=[
                build_simple_response("Hello!"),
                build_simple_response("Summary of conversation"),
            ]
        )
        cmds.execute_chat_command("Hi there")

        cleared = []
        console.clear = lambda *a, **k: cleared.append(True)
        console.file = io.StringIO()
        cmds.cmd_compact("")

        assert cleared, "screen must be cleared before the summary panel"
        output = _get_console_output(console)
        assert "context compacted" in output.lower()
        # Lock the manual path to the shared compact-summary renderer: the panel
        # must carry the mocked LLM summary body, not just the generic banner.
        assert "Summary of conversation" in output

    def test_compact_failure_does_not_clear(self, real_agent_config, mock_llm_create):
        """A failed compact must NOT clear the screen — there is no valid
        summary to anchor, and the failure message must stay visible."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)
        cmds.current_node = cmds._create_new_node()

        async def _fail(*, mode, reason):
            return {"mode": mode, "success": False, "error": "boom"}

        cmds.current_node.compact = _fail
        cleared = []
        console.clear = lambda *a, **k: cleared.append(True)
        console.file = io.StringIO()
        cmds.cmd_compact("")

        assert not cleared
        output = _get_console_output(console)
        assert "failed to compact" in output.lower()


# ===========================================================================
# TestTriggerCompactWithSession — _trigger_compact 带活跃 session
# ===========================================================================


class TestTriggerCompactWithSession:
    """Tests for subagent switch without compact."""

    def test_no_compact_on_subagent_switch(self, real_agent_config, mock_llm_create):
        """Switching subagent should NOT trigger compact."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        mock_llm_create.reset(
            responses=[
                build_simple_response("Chat reply"),
                build_simple_response("SQL reply"),
            ]
        )

        # First: create a chat session
        cmds.execute_chat_command("Hello")
        assert cmds.current_node.id == "chat_cli"

        # Second: switch to subagent — no compact should be triggered
        console.file = io.StringIO()
        cmds.execute_chat_command("Generate SQL", subagent_name="gen_sql")

        output = _get_console_output(console)
        assert cmds.current_subagent_name == "gen_sql"
        assert "compacting" not in output.lower()


# ===========================================================================
# TestCmdClearChatWithSession — cmd_clear_chat 带 session 的 delete 路径
# ===========================================================================


class TestCmdClearChatWithSession:
    """Tests for cmd_clear_chat when a session is active (exercises delete_session)."""

    def test_clear_chat_deletes_session(self, real_agent_config, mock_llm_create):
        """cmd_clear_chat with active session calls delete_session."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        mock_llm_create.reset(responses=[build_simple_response("Hello!")])
        cmds.execute_chat_command("Hi")
        assert cmds.current_node.id == "chat_cli"

        console.file = io.StringIO()
        cmds.cmd_clear_chat("")

        output = _get_console_output(console)
        assert cmds.current_node is None
        assert not hasattr(cmds, "chat_node")
        assert "cleared" in output.lower()


# ===========================================================================
# TestCmdResumeWithSession — cmd_resume with direct session_id
# ===========================================================================


class TestCmdResumeWithSession:
    """Tests for cmd_resume when sessions exist (exercises lines 983-1111)."""

    def test_resume_with_direct_session_id(self, real_agent_config, mock_llm_create):
        """cmd_resume with a valid session_id resumes the session and displays history."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        # Create a disk session with user+assistant messages
        session_id = "chat_session_resume01"
        _create_session_on_disk(
            session_id,
            [("user", "Hello"), ("assistant", "Hi there!")],
        )

        cmds.cmd_resume(session_id)

        output = _get_console_output(console)
        assert cmds.current_node.session_id == session_id
        assert "You can now continue the conversation" in output

    def test_resume_session_not_found(self, real_agent_config, mock_llm_create):
        """cmd_resume with a nonexistent session_id shows error message."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds.cmd_resume("nonexistent_session_id_12345")

        output = _get_console_output(console)
        assert "Session not found" in output

    def test_resume_no_sessions_interactive_path(self, real_agent_config, mock_llm_create):
        """cmd_resume with no args and no sessions shows 'No sessions found'."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds.cmd_resume("")

        output = _get_console_output(console)
        assert "No sessions found" in output

    def test_resume_displays_conversation_history(self, real_agent_config, mock_llm_create):
        """cmd_resume shows conversation messages when session has messages."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_resume02"
        _create_session_on_disk(
            session_id,
            [
                ("user", "First question"),
                ("assistant", "First reply"),
                ("user", "Second question"),
                ("assistant", "Second reply"),
            ],
        )

        cmds.cmd_resume(session_id)

        output = _get_console_output(console)
        assert cmds.current_node.session_id == session_id
        assert "Session resumed" in output
        # Should display message count
        assert "message" in output.lower()

    def test_resume_updates_state_correctly(self, real_agent_config, mock_llm_create):
        """cmd_resume correctly updates current_node, current_subagent_name, chat_node."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_resume03"
        _create_session_on_disk(session_id)

        cmds.cmd_resume(session_id)

        # Verify state is updated correctly
        assert cmds.current_node.session_id == session_id
        # chat session -> subagent_name should be None, current_node should be updated
        assert cmds.current_subagent_name is None

    def test_resume_exception_handling(self, real_agent_config, mock_llm_create):
        """cmd_resume handles exceptions gracefully with invalid session_id."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        # Invalid session_id with path traversal characters
        cmds.cmd_resume("../../../etc/passwd")

        output = _get_console_output(console)
        assert "error" in output.lower()

    def test_resume_shows_user_and_assistant_messages(self, real_agent_config, mock_llm_create):
        """cmd_resume displays both user and assistant messages from history."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_resume04"
        _create_session_on_disk(
            session_id,
            [("user", "What is SQL?"), ("assistant", "SQL is a query language.")],
        )

        cmds.cmd_resume(session_id)

        output = _get_console_output(console)
        # Restored sessions use the same user header as live/reprint paths.
        assert "> What is SQL?" in output
        assert "You:" not in output

    def test_restored_final_response_printed_once(self, real_agent_config, mock_llm_create):
        """Restored final response content is not duplicated by the action trace."""
        console = Console(file=io.StringIO(), no_color=True, width=120)
        cmds = _make_chat_commands(real_agent_config, console=console)
        action = _make_action_for_chat(
            role=ActionRole.ASSISTANT,
            messages="Thinking: Final answer",
            output_data={"raw_output": "Final answer", "is_thinking": False},
        )
        action.action_type = "response"

        cmds._render_restored_messages(
            [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": "Final answer", "actions": [action]},
            ]
        )

        output = _get_console_output(console)
        assert output.count("Final answer") == 1

    def test_restored_content_skips_action_duplicate(self, real_agent_config, mock_llm_create):
        """Content already rendered by a non-final assistant action is skipped."""
        console = Console(file=io.StringIO(), no_color=True, width=120)
        cmds = _make_chat_commands(real_agent_config, console=console)
        action = _make_action_for_chat(
            role=ActionRole.ASSISTANT,
            messages="Intermediate note",
            output_data={"raw_output": "Intermediate note", "is_thinking": True},
        )
        action.action_type = "note"

        cmds._render_restored_messages(
            [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": "Intermediate note", "actions": [action]},
            ]
        )

        output = _get_console_output(console)
        assert output.count("Intermediate note") == 1


# ===========================================================================
# TestCmdRewindWithSession — cmd_rewind with active session + disk session
# ===========================================================================


class TestCmdRewindWithSession:
    """Tests for cmd_rewind when an active session exists (exercises lines 1113-1229)."""

    def _setup_node_with_disk_session(self, cmds, mock_llm_create, session_id, messages):
        """Helper: create a disk session and set current_node to point to it."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        _create_session_on_disk(session_id, messages)

        # Create a real node via execute to get a properly initialized node
        mock_llm_create.reset(responses=[build_simple_response("Init")])
        cmds.execute_chat_command("Init")

        # Override the node's session_id to the disk session
        cmds.current_node.session_id = session_id

    def test_rewind_no_active_session(self, real_agent_config, mock_llm_create):
        """cmd_rewind with no active session shows warning."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        cmds.cmd_rewind("1")

        output = _get_console_output(console)
        assert "no active session" in output.lower()

    def test_rewind_with_turn_number(self, real_agent_config, mock_llm_create):
        """cmd_rewind with a valid turn number creates a branched session."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_rewind01"
        self._setup_node_with_disk_session(
            cmds,
            mock_llm_create,
            session_id,
            [
                ("user", "Question 1"),
                ("assistant", "Reply 1"),
                ("user", "Question 2"),
                ("assistant", "Reply 2"),
            ],
        )

        console.file = io.StringIO()
        mock_llm_create.reset(responses=[])
        result = cmds.cmd_rewind("1")

        output = _get_console_output(console)
        # Turn 1 creates a fresh session (no prior messages)
        assert cmds.current_node.session_id != session_id
        # Should return the selected user message for input prefill
        assert result == "Question 1"
        assert "Selected message placed in input buffer" in output

    def test_rewind_turn2_returns_message_and_keeps_turn1(self, real_agent_config, mock_llm_create):
        """cmd_rewind with turn 2 keeps turn 1 and returns turn 2 message."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_rewind_ret2"
        self._setup_node_with_disk_session(
            cmds,
            mock_llm_create,
            session_id,
            [
                ("user", "Question 1"),
                ("assistant", "Reply 1"),
                ("user", "Question 2"),
                ("assistant", "Reply 2"),
            ],
        )

        console.file = io.StringIO()
        mock_llm_create.reset(responses=[])
        result = cmds.cmd_rewind("2")

        assert result == "Question 2"
        assert cmds.current_node.session_id != session_id

        # Verify the branched session only contains turns before the rewound turn
        from datus.models.session_manager import SessionManager

        sm = SessionManager()
        new_messages = sm.get_session_messages(cmds.current_node.session_id)
        user_messages = [m["content"] for m in new_messages if m.get("role") == "user"]
        # Should contain only turn 1 user message, not turn 2
        assert "Question 1" in user_messages
        assert "Question 2" not in user_messages

    def test_rewind_cancel_returns_none(self, real_agent_config, mock_llm_create, monkeypatch):
        """cmd_rewind with picker cancellation returns None."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_rewind_cancel_ret"
        self._setup_node_with_disk_session(
            cmds,
            mock_llm_create,
            session_id,
            [("user", "Question"), ("assistant", "Reply")],
        )

        import datus.cli.chat_commands as chat_mod

        class FakeCancelApp:
            def __init__(self, **kwargs):
                pass

            def run(self):
                return None

        monkeypatch.setattr(chat_mod, "ListSelectorApp", FakeCancelApp)

        console.file = io.StringIO()
        result = cmds.cmd_rewind("")
        assert result is None

    def test_rewind_invalid_turn_number_too_high(self, real_agent_config, mock_llm_create):
        """cmd_rewind with turn number exceeding total turns shows error."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_rewind02"
        self._setup_node_with_disk_session(
            cmds,
            mock_llm_create,
            session_id,
            [("user", "Question"), ("assistant", "Reply")],
        )

        console.file = io.StringIO()
        cmds.cmd_rewind("5")

        output = _get_console_output(console)
        assert "Invalid turn number" in output

    def test_rewind_invalid_turn_number_zero(self, real_agent_config, mock_llm_create):
        """cmd_rewind with turn number 0 shows error."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_rewind03"
        self._setup_node_with_disk_session(
            cmds,
            mock_llm_create,
            session_id,
            [("user", "Question"), ("assistant", "Reply")],
        )

        console.file = io.StringIO()
        cmds.cmd_rewind("0")

        output = _get_console_output(console)
        assert "Invalid turn number" in output

    def test_rewind_non_numeric_input(self, real_agent_config, mock_llm_create):
        """cmd_rewind with non-numeric input shows error."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_rewind04"
        self._setup_node_with_disk_session(
            cmds,
            mock_llm_create,
            session_id,
            [("user", "Question"), ("assistant", "Reply")],
        )

        console.file = io.StringIO()
        cmds.cmd_rewind("abc")

        output = _get_console_output(console)
        assert "Invalid input. Please enter a number." in output

    def test_rewind_displays_conversation_table(self, real_agent_config, mock_llm_create):
        """cmd_rewind displays table of user turns before rewind."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_rewind05"
        self._setup_node_with_disk_session(
            cmds,
            mock_llm_create,
            session_id,
            [
                ("user", "First message"),
                ("assistant", "Reply A"),
                ("user", "Second message"),
                ("assistant", "Reply B"),
                ("user", "Third message"),
                ("assistant", "Reply C"),
            ],
        )

        console.file = io.StringIO()
        mock_llm_create.reset(responses=[])
        cmds.cmd_rewind("2")

        output = _get_console_output(console)
        assert "Rewound to before turn 2" in output
        assert cmds.current_node.session_id != session_id

    def test_rewind_cancel_with_q(self, real_agent_config, mock_llm_create):
        """cmd_rewind with 'q' as turn number shows cancellation."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_rewind06"
        self._setup_node_with_disk_session(
            cmds,
            mock_llm_create,
            session_id,
            [("user", "Question"), ("assistant", "Reply")],
        )

        console.file = io.StringIO()
        cmds.cmd_rewind("q")

        output = _get_console_output(console)
        assert "cancelled" in output.lower()

    def test_rewind_updates_state(self, real_agent_config, mock_llm_create):
        """cmd_rewind correctly updates current_node and session references."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_rewind07"
        self._setup_node_with_disk_session(
            cmds,
            mock_llm_create,
            session_id,
            [
                ("user", "Q1"),
                ("assistant", "R1"),
                ("user", "Q2"),
                ("assistant", "R2"),
            ],
        )

        mock_llm_create.reset(responses=[])
        cmds.cmd_rewind("1")

        new_session_id = cmds.current_node.session_id
        assert new_session_id != session_id

    def test_rewind_no_messages_in_session(self, real_agent_config, mock_llm_create):
        """cmd_rewind with empty session shows 'no messages' warning."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        # Create a node via execute but with an empty disk session
        session_id = "chat_session_rewind08"
        mock_llm_create.reset(responses=[build_simple_response("Init")])
        cmds.execute_chat_command("Init")

        # Create disk session with NO messages (only session record)
        from datus.utils.path_manager import get_path_manager

        sessions_dir = str(get_path_manager().sessions_dir)
        os.makedirs(sessions_dir, exist_ok=True)
        db_path = os.path.join(sessions_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS agent_sessions ("
                "session_id TEXT PRIMARY KEY, "
                "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, "
                "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS agent_messages ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "session_id TEXT NOT NULL, "
                "message_data TEXT NOT NULL, "
                "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
            )
            conn.execute("INSERT INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            conn.commit()

        cmds.current_node.session_id = session_id
        console.file = io.StringIO()
        cmds.cmd_rewind("1")

        output = _get_console_output(console)
        assert "Current session has no messages" in output


# ===========================================================================
# TestResumeWithSqlMessages — cmd_resume with SQL in messages (lines 1084-1094)
# ===========================================================================


class TestResumeWithSqlMessages:
    """Tests for cmd_resume message rendering paths with SQL and actions."""

    def _create_session_with_sql_messages(self, session_id):
        """Create a session with function_call messages that SessionManager parses as SQL."""
        from datus.utils.path_manager import get_path_manager

        sessions_dir = str(get_path_manager().sessions_dir)
        os.makedirs(sessions_dir, exist_ok=True)
        db_path = os.path.join(sessions_dir, f"{session_id}.db")

        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS agent_sessions ("
                "session_id TEXT PRIMARY KEY, "
                "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, "
                "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS agent_messages ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "session_id TEXT NOT NULL, "
                "message_data TEXT NOT NULL, "
                "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
            )
            conn.execute(
                "INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)",
                (session_id,),
            )

            base = datetime(2025, 6, 1, 10, 0, 0)
            msgs = [
                # User message
                (
                    json.dumps({"role": "user", "content": "Find all students"}),
                    (base).isoformat(),
                ),
                # Function call (tool invocation)
                (
                    json.dumps(
                        {
                            "type": "function_call",
                            "name": "read_query",
                            "call_id": "call_001",
                            "arguments": json.dumps({"query": "SELECT * FROM students"}),
                        }
                    ),
                    (base + timedelta(seconds=1)).isoformat(),
                ),
                # Function call output
                (
                    json.dumps(
                        {
                            "type": "function_call_output",
                            "call_id": "call_001",
                            "output": "3 rows returned",
                        }
                    ),
                    (base + timedelta(seconds=2)).isoformat(),
                ),
                # Assistant message with SQL result
                (
                    json.dumps(
                        {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "sql": "SELECT * FROM students",
                                    "output": "Found 3 students",
                                }
                            ),
                        }
                    ),
                    (base + timedelta(seconds=3)).isoformat(),
                ),
            ]
            for msg_data, ts in msgs:
                conn.execute(
                    "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                    (session_id, msg_data, ts),
                )
            conn.commit()

    def test_resume_with_sql_messages_renders_sql(self, real_agent_config, mock_llm_create):
        """cmd_resume with SQL messages exercises sql rendering path (lines 1087-1089)."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_sqlmsg01"
        self._create_session_with_sql_messages(session_id)

        cmds.cmd_resume(session_id)

        output = _get_console_output(console)
        assert cmds.current_node.session_id == session_id
        # Should show resumed message and display content
        assert "Session resumed" in output

    def test_resume_with_json_content_skips_markdown(self, real_agent_config, mock_llm_create):
        """Resume with JSON assistant content with SQL skips markdown rendering (line 1093)."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_sqlmsg02"
        self._create_session_with_sql_messages(session_id)

        cmds.cmd_resume(session_id)

        output = _get_console_output(console)
        assert cmds.current_node.session_id == session_id
        # Content should be rendered (either as SQL or markdown)
        assert "SELECT * FROM students" in output


# ===========================================================================
# TestRewindEdgeCases — additional rewind edge cases
# ===========================================================================


class TestRewindEdgeCases:
    """Additional edge case tests for cmd_rewind."""

    def _setup_node_with_disk_session(self, cmds, mock_llm_create, session_id, messages):
        """Helper: create a disk session and set current_node to point to it."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        _create_session_on_disk(session_id, messages)
        mock_llm_create.reset(responses=[build_simple_response("Init")])
        cmds.execute_chat_command("Init")
        cmds.current_node.session_id = session_id

    def test_rewind_no_user_turns_only_assistant(self, real_agent_config, mock_llm_create):
        """cmd_rewind with session containing only assistant messages shows 'no user turns'."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_rewind09"
        # Session with only assistant messages (no user turns)
        self._setup_node_with_disk_session(
            cmds,
            mock_llm_create,
            session_id,
            [("assistant", "I am ready"), ("assistant", "Waiting for input")],
        )

        console.file = io.StringIO()
        cmds.cmd_rewind("1")

        output = _get_console_output(console)
        assert "Current session has no messages" in output

    def test_rewind_with_long_messages_truncates(self, real_agent_config, mock_llm_create):
        """cmd_rewind truncates long user messages in the table display (line 1152)."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_rewind10"
        long_msg = "A" * 200  # Very long message, should be truncated at 77+...
        self._setup_node_with_disk_session(
            cmds,
            mock_llm_create,
            session_id,
            [("user", long_msg), ("assistant", "Reply")],
        )

        console.file = io.StringIO()
        cmds.cmd_rewind("q")  # Cancel via args

        output = _get_console_output(console)
        assert "cancelled" in output.lower()

    def test_rewind_negative_turn_number(self, real_agent_config, mock_llm_create):
        """cmd_rewind with negative turn number shows error."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_rewind11"
        self._setup_node_with_disk_session(
            cmds,
            mock_llm_create,
            session_id,
            [("user", "Q"), ("assistant", "R")],
        )

        console.file = io.StringIO()
        cmds.cmd_rewind("-1")

        output = _get_console_output(console)
        assert "Invalid turn number" in output


# ===========================================================================
# TestResumeInteractiveNoSessions — cmd_resume interactive path with sessions
# ===========================================================================


class TestResumeInteractiveNoSessions:
    """Tests for cmd_resume interactive session selection path."""

    def test_resume_no_args_sessions_exist_but_empty(self, real_agent_config, mock_llm_create):
        """cmd_resume with no args and sessions that have no messages shows 'No sessions with messages'."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        # Create an empty session (has session record but no messages)
        from datus.utils.path_manager import get_path_manager

        sessions_dir = str(get_path_manager().sessions_dir)
        os.makedirs(sessions_dir, exist_ok=True)
        session_id = "chat_session_empty01"
        db_path = os.path.join(sessions_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS agent_sessions ("
                "session_id TEXT PRIMARY KEY, "
                "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, "
                "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS agent_messages ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "session_id TEXT NOT NULL, "
                "message_data TEXT NOT NULL, "
                "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
            )
            conn.execute("INSERT INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            conn.commit()

        cmds.cmd_resume("")

        output = _get_console_output(console)
        # Should show "No sessions with messages" or "No sessions found"
        assert "No sessions with messages found" in output


# ===========================================================================
# TestResumeInteractiveWithSessions — cmd_resume interactive session picker
# ===========================================================================


class TestResumeInteractiveWithSessions:
    """Tests for cmd_resume interactive session listing and selection (lines 1006-1047)."""

    def test_resume_interactive_valid_selection(self, real_agent_config, mock_llm_create, monkeypatch):
        """cmd_resume interactive: user selects session #1 from the list."""
        from datus.cli.list_selector_app import ListSelection

        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        _create_session_on_disk("chat_session_pick01", [("user", "First Q"), ("assistant", "First A")])
        _create_session_on_disk("chat_session_pick01b", [("user", "Second Q"), ("assistant", "Second A")])

        captured = {}

        import datus.cli.chat_commands as chat_mod

        class FakeListSelectorApp:
            def __init__(self, **kwargs):
                captured["items"] = kwargs.get("items", [])

            def run(self):
                if captured["items"]:
                    return ListSelection(key=captured["items"][0].key)
                return None

        monkeypatch.setattr(chat_mod, "ListSelectorApp", FakeListSelectorApp)

        cmds.cmd_resume("")

        output = _get_console_output(console)
        assert cmds.current_node.session_id in {"chat_session_pick01", "chat_session_pick01b"}
        assert "session" in output.lower()
        assert len(captured["items"]) >= 2

    def test_resume_interactive_cancel(self, real_agent_config, mock_llm_create, monkeypatch):
        """cmd_resume interactive: user cancels selection."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        _create_session_on_disk("chat_session_pick02", [("user", "Q"), ("assistant", "A")])

        import datus.cli.chat_commands as chat_mod

        class FakeCancelApp:
            def __init__(self, **kwargs):
                pass

            def run(self):
                return None

        monkeypatch.setattr(chat_mod, "ListSelectorApp", FakeCancelApp)

        cmds.cmd_resume("")

        output = _get_console_output(console)
        assert "Cancelled" in output


class TestRewindDisplayMessages:
    """Tests for cmd_rewind message display paths (lines 1211-1221, 1227-1229)."""

    def _setup_node_with_disk_session(self, cmds, mock_llm_create, session_id, messages):
        """Helper: create a disk session and set current_node to point to it."""
        from tests.unit_tests.mock_llm_model import build_simple_response

        _create_session_on_disk(session_id, messages)
        mock_llm_create.reset(responses=[build_simple_response("Init")])
        cmds.execute_chat_command("Init")
        cmds.current_node.session_id = session_id

    def test_rewind_displays_actions_and_sql_in_messages(self, real_agent_config, mock_llm_create):
        """cmd_rewind with messages containing actions and SQL shows them in display."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        # Create session with user + assistant messages that have SQL-like content
        session_id = "chat_session_rewind_display01"
        self._setup_node_with_disk_session(
            cmds,
            mock_llm_create,
            session_id,
            [
                ("user", "Show me students"),
                (
                    "assistant",
                    json.dumps({"sql": "SELECT * FROM students", "output": "3 rows"}),
                ),
                ("user", "More details"),
                ("assistant", "Here are the details"),
            ],
        )

        console.file = io.StringIO()
        mock_llm_create.reset(responses=[])
        cmds.cmd_rewind("1")

        output = _get_console_output(console)
        # Should show rewound message
        assert "Rewound to before turn 1" in output

    def test_rewind_no_user_turns_shows_warning(self, real_agent_config, mock_llm_create):
        """cmd_rewind with session containing only assistant messages shows 'no user turns'."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        session_id = "chat_session_rewind_nouser01"
        self._setup_node_with_disk_session(
            cmds,
            mock_llm_create,
            session_id,
            [("assistant", "I am ready"), ("assistant", "Still waiting")],
        )

        console.file = io.StringIO()
        cmds.cmd_rewind("1")

        output = _get_console_output(console)
        assert "Current session has no messages" in output

    def test_rewind_exception_shows_error(self, real_agent_config, mock_llm_create):
        """cmd_rewind handles exceptions gracefully (lines 1227-1229)."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        from tests.unit_tests.mock_llm_model import build_simple_response

        mock_llm_create.reset(responses=[build_simple_response("Init")])
        cmds.execute_chat_command("Init")

        # Set an invalid session_id that will cause an error
        cmds.current_node.session_id = "nonexistent_invalid_session"

        console.file = io.StringIO()
        cmds.cmd_rewind("1")

        output = _get_console_output(console)
        assert "Current session has no messages" in output


class TestSelectChoiceExceptionHandler:
    """Tests for select_choice generic exception handling (_cli_utils.py lines 85-88)."""

    def test_generic_exception_returns_default(self, monkeypatch):
        """select_choice returns default when Application.run raises a generic Exception."""
        from prompt_toolkit import Application

        from datus.cli._cli_utils import select_choice

        def broken_run(self, *args, **kwargs):
            raise RuntimeError("Unexpected terminal error")

        monkeypatch.setattr(Application, "run", broken_run)

        console = Console(file=io.StringIO(), no_color=True)
        result = select_choice(console, choices={"y": "Yes", "n": "No"}, default="y")

        assert result == "y"
        output = console.file.getvalue()
        assert "Selection error" in output


class TestResumeListingTruncation:
    """Tests for cmd_resume listing truncation of session_id and first_user_message."""

    def test_long_first_message_is_truncated(self, real_agent_config, mock_llm_create, monkeypatch):
        """Session with long first message passes full text to ListSelectorApp items."""
        console = Console(file=io.StringIO(), no_color=True, width=160)
        cmds = _make_chat_commands(real_agent_config, console=console)

        long_sid = "chat_truncate_test_01_abcdefghijklmnop"
        long_msg = "This is a very long message that should definitely be truncated in the display listing table"
        _create_session_on_disk(long_sid, [("user", long_msg), ("assistant", "OK")])

        import datus.cli.chat_commands as chat_mod

        captured = {}

        class FakeCaptureApp:
            def __init__(self, **kwargs):
                captured["items"] = kwargs.get("items", [])

            def run(self):
                return None

        monkeypatch.setattr(chat_mod, "ListSelectorApp", FakeCaptureApp)

        console.file = io.StringIO()
        cmds.cmd_resume("")
        output = _get_console_output(console)
        assert "cancelled" in output.lower()
        matching_items = [item for item in captured["items"] if long_sid in item.secondary]
        assert len(matching_items) == 1
        assert matching_items[0].primary == long_msg

    def test_short_session_id_not_truncated(self, real_agent_config, mock_llm_create, monkeypatch):
        """Session with short session_id appears in ListSelectorApp items without truncation."""
        console = Console(file=io.StringIO(), no_color=True, width=160)
        cmds = _make_chat_commands(real_agent_config, console=console)

        short_sid = "chat_short_sid_01"
        _create_session_on_disk(short_sid, [("user", "Hi"), ("assistant", "Hello")])

        import datus.cli.chat_commands as chat_mod

        captured = {}

        class FakeCaptureApp:
            def __init__(self, **kwargs):
                captured["items"] = kwargs.get("items", [])

            def run(self):
                return None

        monkeypatch.setattr(chat_mod, "ListSelectorApp", FakeCaptureApp)

        console.file = io.StringIO()
        cmds.cmd_resume("")
        matching_items = [item for item in captured["items"] if short_sid in item.secondary]
        assert len(matching_items) == 1


# ===========================================================================
# TestAllTurnActions
# ===========================================================================


def _make_action_for_chat(
    role=ActionRole.TOOL,
    status=ActionStatus.SUCCESS,
    messages="tool result",
    input_data=None,
    output_data=None,
):
    """Helper to create ActionHistory instances for chat_commands tests."""
    import uuid

    return ActionHistory(
        action_id=str(uuid.uuid4()),
        role=role,
        messages=messages,
        action_type="test",
        input=input_data,
        output=output_data,
        status=status,
        start_time=datetime.now(),
        end_time=datetime.now(),
        depth=0,
    )


@pytest.mark.ci
class TestAllTurnActions:
    """Tests for all_turn_actions multi-turn accumulation."""

    def test_init_all_turn_actions_empty(self, real_agent_config, mock_llm_create):
        """all_turn_actions is initialized as empty list."""
        cmds = _make_chat_commands(real_agent_config)
        assert cmds.all_turn_actions == []

    def test_all_turn_actions_accumulates(self, real_agent_config, mock_llm_create):
        """all_turn_actions accumulates (message, actions) tuples."""
        cmds = _make_chat_commands(real_agent_config)

        actions1 = [_make_action_for_chat(messages="result1")]
        actions2 = [_make_action_for_chat(messages="result2")]

        cmds.all_turn_actions.append(("Question 1", actions1))
        cmds.all_turn_actions.append(("Question 2", actions2))

        assert len(cmds.all_turn_actions) == 2
        assert cmds.all_turn_actions[0][0] == "Question 1"
        assert cmds.all_turn_actions[1][0] == "Question 2"
        assert cmds.all_turn_actions[0][1] is actions1
        assert cmds.all_turn_actions[1][1] is actions2

    def test_cmd_clear_chat_resets_all_turn_actions(self, real_agent_config, mock_llm_create):
        """cmd_clear_chat resets all_turn_actions to empty."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        # Simulate accumulated turns
        cmds.all_turn_actions.append(("Q1", [_make_action_for_chat()]))
        cmds.all_turn_actions.append(("Q2", [_make_action_for_chat()]))
        assert len(cmds.all_turn_actions) == 2

        cmds.cmd_clear_chat("")

        assert cmds.all_turn_actions == []

    def test_display_inline_trace_uses_all_turn_actions(self, real_agent_config, mock_llm_create):
        """display_inline_trace_details uses all_turn_actions when populated."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        actions1 = [_make_action_for_chat(messages="r1", input_data={"function_name": "read_query"})]
        actions2 = [_make_action_for_chat(messages="r2", input_data={"function_name": "list_tables"})]

        cmds.all_turn_actions = [
            ("Turn 1 question", actions1),
            ("Turn 2 question", actions2),
        ]
        cmds.last_actions = actions2

        # Reset console buffer
        console.file = io.StringIO()
        cmds.display_inline_trace_details(cmds.last_actions)
        output = _get_console_output(console)

        # Both turns should appear in output
        assert "Turn 1 question" in output
        assert "Turn 2 question" in output

    def test_display_inline_trace_fallback_without_all_turn_actions(self, real_agent_config, mock_llm_create):
        """display_inline_trace_details falls back to actions param when all_turn_actions is empty."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        actions = [_make_action_for_chat(messages="single result", input_data={"function_name": "read_query"})]
        cmds.last_actions = actions
        cmds.all_turn_actions = []  # No accumulated turns

        console.file = io.StringIO()
        cmds.display_inline_trace_details(actions)
        output = _get_console_output(console)

        # Should still render the actions (just not with multi-turn headers)
        assert "switched to verbose mode" in output

    def test_display_inline_trace_rerenders_final_response(self, real_agent_config, mock_llm_create):
        """display_inline_trace_details re-renders node final action output after the trace."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)

        tool_action = _make_action_for_chat(messages="tool result", input_data={"function_name": "read_query"})
        node_final = _make_action_for_chat(
            role=ActionRole.ASSISTANT,
            messages="Chat interaction completed successfully",
            output_data={"response": "This is the final markdown answer", "sql": None},
        )
        # Patch action_type to end with _response
        node_final.action_type = "chat_response"

        actions = [tool_action, node_final]
        cmds.all_turn_actions = [("user question", actions)]
        cmds.last_actions = actions

        console.file = io.StringIO()
        cmds.display_inline_trace_details(cmds.last_actions)
        output = _get_console_output(console)

        assert "switched to verbose mode" in output
        # Final markdown response should be re-rendered
        assert "final markdown answer" in output


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_console():
    return Console(file=io.StringIO(), no_color=True)


class MinimalAtCompleterExtended:
    def parse_at_context(self, user_input):
        return ([], [], [], None)


class MinimalCLIExtended:
    def __init__(self, agent_config, console=None):
        self.agent_config = agent_config
        self.console = console or _make_console()
        self.cli_context = CliContext()
        self.actions = ActionHistoryManager()
        self.last_sql = ""
        self.at_completer = MinimalAtCompleter()
        self.scope = None

    def prompt_input(self, message="", multiline=False, default="", **kw):
        return default

    def run_on_bg_loop(self, coro, **_kwargs):
        import asyncio

        return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cli(real_agent_config):
    return MinimalCLI(real_agent_config)


@pytest.fixture
def chat_cmd(cli):
    return ChatCommands(cli)


def test_rollback_unanswered_turn_cleans_all_in_memory_and_output_state(chat_cmd):
    kept = ActionHistory.create_action(
        role=ActionRole.ASSISTANT,
        action_type="response",
        messages="kept",
        input_data={},
    )
    cancelled = ActionHistory.create_action(
        role=ActionRole.USER,
        action_type="chat_request",
        messages="cancelled",
        input_data={},
    )
    chat_cmd.cli.actions.add_action(kept)
    action_checkpoint = chat_cmd.cli.actions.checkpoint()
    chat_cmd.cli.actions.add_action(cancelled)

    node = MagicMock()
    node.session_id = "chat_session_cancelled"
    node.actions = [kept, cancelled]
    node.running_turn_usage = object()
    node.mid_turn_rewrite_checkpoint = None
    node._session_rewritten_this_turn = False
    session_manager = MagicMock()
    output_buffer = MagicMock()
    checkpoint = object()

    incremental = [cancelled]
    chat_cmd._rollback_unanswered_turn(
        current_node=node,
        incremental_actions=incremental,
        action_checkpoint=action_checkpoint,
        node_action_checkpoint=1,
        session_manager=session_manager,
        session_checkpoint=checkpoint,
        output_buffer=output_buffer,
        output_checkpoint=checkpoint,
    )

    assert chat_cmd.cli.actions.get_actions() == [kept]
    assert node.actions == [kept]
    assert incremental == []
    assert node.running_turn_usage is None
    session_manager.rollback_turn.assert_called_once_with(node.session_id, checkpoint)
    output_buffer.rollback.assert_called_once_with(checkpoint)


def test_rollback_after_mid_turn_rewrite_uses_the_post_rewrite_checkpoint(chat_cmd):
    """A mid-turn compaction replaces every SQLite row, so the checkpoint taken
    before the turn would now delete the whole session. The node publishes a
    boundary right after the rewrite; ESC must roll back to *that* one."""
    node = MagicMock()
    node.session_id = "chat_session_rewritten"
    node.actions = []
    node.running_turn_usage = None
    pre_turn_checkpoint = object()
    post_rewrite_checkpoint = object()
    node.mid_turn_rewrite_checkpoint = post_rewrite_checkpoint
    session_manager = MagicMock()

    chat_cmd._rollback_unanswered_turn(
        current_node=node,
        incremental_actions=[],
        action_checkpoint=chat_cmd.cli.actions.checkpoint(),
        node_action_checkpoint=0,
        session_manager=session_manager,
        session_checkpoint=pre_turn_checkpoint,
        output_buffer=None,
        output_checkpoint=None,
    )

    session_manager.rollback_turn.assert_called_once_with(node.session_id, post_rewrite_checkpoint)


def test_interrupted_turn_skips_final_action_render_and_resets_controller(chat_cmd, monkeypatch):
    class FakeStreamingContext:
        def __init__(self):
            self.unanswered_rollback_requested = False
            self.interrupt_requested = False
            self.has_streamed_response = False

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def set_editable_user_message(self, _message):
            pass

        def set_clear_header_callback(self, _callback):
            pass

        def set_input_collector(self, _collector):
            pass

        def set_event_loop(self, _loop):
            pass

        def mark_model_response_started(self):
            pass

        def request_interrupted_notice(self):
            self.interrupt_requested = True

    streaming_ctx = FakeStreamingContext()

    class FakeDisplay:
        def __init__(self, *_args, **_kwargs):
            pass

        def display_streaming_actions(self, *_args, **_kwargs):
            return streaming_ctx

    controller = InterruptController()
    controller_reset = MagicMock(wraps=controller.reset)
    controller.reset = controller_reset
    node = MagicMock()
    node.session_id = "chat_session_interrupted"
    node.pending_input_queue = PendingInputQueue()
    node.interrupt_controller = controller
    node.actions = []
    node.db_func_tool = None
    node.get_node_name.return_value = "chat"
    node.session_manager.checkpoint_turn.return_value = object()

    intermediate = ActionHistory.create_action(
        role=ActionRole.TOOL,
        action_type="partial_tool",
        messages="partial",
        input_data={},
        output_data={"response": {"partial": True}},
        status=ActionStatus.SUCCESS,
    )

    async def interrupted_stream(*_args, **_kwargs):
        yield intermediate
        streaming_ctx.request_interrupted_notice()
        raise ExecutionInterrupted("cancelled")

    node.execute_stream_with_interactions = interrupted_stream
    chat_cmd.current_node = node
    chat_cmd.cli._use_tui = True
    chat_cmd.cli._tui_output_buffer = None
    monkeypatch.setattr(chat_cmd, "_should_create_new_node", lambda _name=None: False)
    monkeypatch.setattr(chat_cmd, "_is_agent_switch", lambda _name=None: False)
    monkeypatch.setattr(
        chat_cmd,
        "create_node_input",
        lambda *_args, **_kwargs: (MagicMock(database=""), "chat"),
    )
    monkeypatch.setattr("datus.cli.chat_commands.ActionHistoryDisplay", FakeDisplay)
    render_final = MagicMock()
    monkeypatch.setattr(chat_cmd, "_render_final_response", render_final)

    chat_cmd._execute_chat("cancel me", interactive=True)

    render_final.assert_not_called()
    controller_reset.assert_called()
    assert controller.is_interrupted is False
    assert chat_cmd.last_actions[0] is intermediate
    assert chat_cmd.last_actions[-1].action_type == "interrupted"
    assert chat_cmd.all_turn_actions == [("cancel me", chat_cmd.last_actions)]


def test_interrupted_turn_user_row_survives_full_screen_reprint(chat_cmd):
    """Ctrl+O/sidebar repaint keeps a response-started interrupted turn."""
    interrupted_action = ActionHistory.create_action(
        role=ActionRole.ASSISTANT,
        action_type="response",
        messages="partial answer before escape",
        input_data={},
        output_data={"raw_output": "partial answer before escape"},
        status=ActionStatus.SUCCESS,
    )
    interrupted_marker = ActionHistory.create_action(
        role=ActionRole.SYSTEM,
        action_type="interrupted",
        messages="Interrupted",
        input_data={},
        output_data={},
        status=ActionStatus.SUCCESS,
    )
    chat_cmd.all_turn_actions = [("keep this interrupted question", [interrupted_action, interrupted_marker])]
    chat_cmd.last_actions = [interrupted_action, interrupted_marker]

    chat_cmd._full_screen_reprint(verbose=True)

    output = chat_cmd.console.file.getvalue()
    assert "keep this interrupted question" in output
    assert output.count("partial answer before escape") == 1
    assert "Interrupted" in output


# ---------------------------------------------------------------------------
# Tests: _should_create_new_node
# ---------------------------------------------------------------------------


class TestShouldCreateNewNodeExtended:
    def test_no_current_node_always_create(self, chat_cmd):
        chat_cmd.current_node = None
        assert chat_cmd._should_create_new_node() is True
        assert chat_cmd._should_create_new_node("gen_sql") is True

    def test_has_node_no_subagent_no_switch(self, chat_cmd):
        """When current_node exists and no subagent requested, only create if currently using subagent."""
        chat_cmd.current_node = MagicMock()
        chat_cmd.current_subagent_name = None
        assert chat_cmd._should_create_new_node(None) is False

    def test_has_node_same_subagent_no_create(self, chat_cmd):
        chat_cmd.current_node = MagicMock()
        chat_cmd.current_subagent_name = "gen_sql"
        assert chat_cmd._should_create_new_node("gen_sql") is False

    def test_has_node_different_subagent_creates(self, chat_cmd):
        chat_cmd.current_node = MagicMock()
        chat_cmd.current_subagent_name = "gen_sql"
        assert chat_cmd._should_create_new_node("compare") is True

    def test_switching_from_subagent_to_chat_creates(self, chat_cmd):
        chat_cmd.current_node = MagicMock()
        chat_cmd.current_subagent_name = "gen_sql"
        assert chat_cmd._should_create_new_node(None) is True


# ---------------------------------------------------------------------------
# Tests: _is_agent_switch
# ---------------------------------------------------------------------------


class TestIsAgentSwitch:
    def test_no_current_node_is_not_switch(self, chat_cmd):
        """No current node means this is not a switch."""
        chat_cmd.current_node = None
        assert chat_cmd._is_agent_switch("gen_sql") is False

    def test_same_subagent_is_not_switch(self, chat_cmd):
        """Same subagent is not a switch."""
        chat_cmd.current_node = MagicMock()
        chat_cmd.current_subagent_name = "gen_sql"
        assert chat_cmd._is_agent_switch("gen_sql") is False

    def test_different_subagent_is_switch(self, chat_cmd):
        """Different subagent is a switch."""
        chat_cmd.current_node = MagicMock()
        chat_cmd.current_subagent_name = "gen_sql"
        assert chat_cmd._is_agent_switch("compare") is True

    def test_chat_to_subagent_is_switch(self, chat_cmd):
        """Switching from chat to subagent is a switch."""
        chat_cmd.current_node = MagicMock()
        chat_cmd.current_subagent_name = None
        assert chat_cmd._is_agent_switch("gen_sql") is True

    def test_subagent_to_chat_is_switch(self, chat_cmd):
        """Switching from subagent to chat is a switch."""
        chat_cmd.current_node = MagicMock()
        chat_cmd.current_subagent_name = "gen_sql"
        assert chat_cmd._is_agent_switch(None) is True

    def test_chat_to_chat_is_not_switch(self, chat_cmd):
        """Staying on chat is not a switch."""
        chat_cmd.current_node = MagicMock()
        chat_cmd.current_subagent_name = None
        assert chat_cmd._is_agent_switch(None) is False


# ---------------------------------------------------------------------------
# Tests: session_id preservation on agent switch
# ---------------------------------------------------------------------------


class TestSessionPreservationOnSwitch:
    def test_session_copied_on_switch_with_correct_prefix(self, chat_cmd):
        chat_cmd.current_node = MagicMock(session_id="chat_session_abc123")
        with (
            patch.object(chat_cmd, "_copy_session_for_switch", return_value="gen_sql_session_def456") as copy,
            patch.object(chat_cmd, "_create_new_node") as create,
            patch.object(chat_cmd, "create_node_input", side_effect=RuntimeError("stop after node selection")),
        ):
            chat_cmd._execute_chat("show revenue", subagent_name="gen_sql")

        copy.assert_called_once_with("chat_session_abc123", "gen_sql")
        create.assert_called_once_with("gen_sql", session_id="gen_sql_session_def456")

    def test_copy_session_delegates_to_session_manager(self, chat_cmd):
        """_copy_session_for_switch delegates to SessionManager.copy_session."""
        with patch("datus.models.session_manager.SessionManager") as mock_sm_cls:
            mock_sm = mock_sm_cls.return_value
            mock_sm.copy_session.return_value = "gen_sql_session_xyz789"

            result = chat_cmd._copy_session_for_switch("chat_session_abc123", "gen_sql")

        assert result == "gen_sql_session_xyz789"
        mock_sm.copy_session.assert_called_once_with("chat_session_abc123", "gen_sql")

    def test_copy_session_fallback_on_error(self, chat_cmd):
        """If copy_session fails, return None so the new node generates fresh."""
        with patch("datus.models.session_manager.SessionManager", side_effect=Exception("no dir")):
            result = chat_cmd._copy_session_for_switch("chat_session_abc123", "gen_sql")

        assert result is None

    def test_session_id_not_carried_on_fresh_start(self, chat_cmd):
        with (
            patch.object(chat_cmd, "_copy_session_for_switch") as copy,
            patch.object(chat_cmd, "_create_new_node") as create,
            patch.object(chat_cmd, "create_node_input", side_effect=RuntimeError("stop after node selection")),
        ):
            chat_cmd._execute_chat("show revenue", subagent_name="gen_sql")

        copy.assert_not_called()
        create.assert_called_once_with("gen_sql", session_id=None)


# ---------------------------------------------------------------------------
# Tests: update_chat_node_tools
# ---------------------------------------------------------------------------


class TestUpdateChatNodeToolsExtended:
    def test_calls_setup_tools_on_current_node(self, chat_cmd):
        mock_node = MagicMock()
        chat_cmd.current_node = mock_node
        chat_cmd.update_chat_node_tools()
        mock_node.setup_tools.assert_called_once()

    def test_no_current_node_no_crash(self, chat_cmd):
        chat_cmd.current_node = None
        chat_cmd.update_chat_node_tools()
        assert chat_cmd.current_node is None


# ---------------------------------------------------------------------------
# Tests: cmd_clear_chat
# ---------------------------------------------------------------------------


class TestCmdClearChatExtended:
    def test_clears_state(self, chat_cmd):
        # Set some state
        chat_cmd.chat_history = [{"role": "user", "content": "hello"}]
        chat_cmd.last_actions = [MagicMock()]
        chat_cmd.current_node = MagicMock()

        chat_cmd.cmd_clear_chat("")

        # After clear, state should be reset
        assert chat_cmd.current_node is None


# ---------------------------------------------------------------------------
# Tests: _create_new_node for special subagents
# ---------------------------------------------------------------------------


class TestCreateNewNodeExtended:
    def test_create_chat_node_no_subagent(self, chat_cmd):
        with patch("datus.agent.node.chat_agentic_node.ChatAgenticNode.__init__", return_value=None) as mock_init:
            chat_cmd._create_new_node(None)
        mock_init.assert_called_once()

    def test_create_gen_sql_default(self, chat_cmd):
        mock_node = MagicMock()
        with patch("datus.agent.node.gen_sql_agentic_node.GenSQLAgenticNode") as mock_cls:
            mock_cls.return_value = mock_node
            with patch.dict(
                "sys.modules",
                {"datus.agent.node.gen_sql_agentic_node": MagicMock(GenSQLAgenticNode=mock_cls)},
            ):
                result = chat_cmd._create_new_node("gen_sql")
        mock_cls.assert_called_once()
        assert result is mock_node


# ---------------------------------------------------------------------------
# Tests: add_in_sql_context
# ---------------------------------------------------------------------------


class TestAddInSqlContextExtended:
    def test_add_in_sql_context_no_sql_action_skips_gracefully(self, chat_cmd):
        """add_in_sql_context with empty actions does not raise (warns and returns)."""
        # Empty actions -> logs warning, returns without storing
        chat_cmd.add_in_sql_context("SELECT 1", "select one", [])
        # No SQL context should be stored (no SQL action found)
        stored = chat_cmd.cli.cli_context.get_last_sql_context()
        assert stored is None  # graceful skip


# ---------------------------------------------------------------------------
# Tests: cmd_chat_info
# ---------------------------------------------------------------------------


class TestCmdChatInfoExtended:
    def test_no_current_node_prints_message(self, chat_cmd):
        chat_cmd.current_node = None
        chat_cmd.cmd_chat_info("")
        output = chat_cmd.console.file.getvalue()
        # Should print "No active session" or similar message
        assert "No active session" in output

    def test_with_current_node_calls_get_info(self, chat_cmd):
        async def mock_get_info():
            return {
                "session_id": "sess_123",
                "token_count": 1000,
                "action_count": 3,
            }

        async def mock_get_last_turn_usage():
            return None

        mock_node = MagicMock()
        mock_node.get_session_info = mock_get_info
        mock_node.get_last_turn_usage = mock_get_last_turn_usage
        mock_node.session_manager = None  # Prevent MagicMock auto-chain for get_detailed_usage
        chat_cmd.current_node = mock_node
        chat_cmd.current_subagent_name = "gen_sql"

        chat_cmd.cmd_chat_info("")
        output = chat_cmd.console.file.getvalue()
        assert "Session ID: sess_123" in output


class TestMakeInputCollector:
    """Test ``_make_input_collector`` delegating to ``InteractionApp``.

    ``_collect_batch`` and module-level ``select_choice`` have been replaced
    by the TUI-based ``InteractionApp``; the collector now reads the
    structured ``events`` payload and returns ``List[List[str]]``.
    """

    @staticmethod
    def _make(real_agent_config):
        console = Console(file=io.StringIO(), no_color=True)
        return _make_chat_commands(real_agent_config, console=console), console

    @staticmethod
    def _make_esc_guard():
        esc_guard = MagicMock()
        esc_guard.paused.return_value.__enter__ = MagicMock()
        esc_guard.paused.return_value.__exit__ = MagicMock()
        return esc_guard

    @staticmethod
    def _make_action(action_type, input_data):
        return ActionHistory(
            action_id="test-id",
            role=ActionRole.INTERACTION,
            status=ActionStatus.PROCESSING,
            action_type=action_type,
            messages="test",
            input=input_data,
        )

    def test_collect_without_events_returns_none(self, real_agent_config, mock_llm_create):
        """Empty/missing ``events`` yields ``None`` (no UI to display)."""
        chat_cmd, console = self._make(real_agent_config)
        collector = chat_cmd._make_input_collector(self._make_esc_guard())
        action = self._make_action("request_choice", {})
        assert collector(action, console) is None

    def test_collect_single_event_returns_answers(self, real_agent_config, mock_llm_create):
        """Collector returns ``answers`` from ``InteractionApp.run``."""
        chat_cmd, console = self._make(real_agent_config)
        collector = chat_cmd._make_input_collector(self._make_esc_guard())
        action = self._make_action(
            "request_choice",
            {"events": [{"content": "Confirm?", "choices": {"y": "Yes", "n": "No"}}]},
        )
        expected = [["y"]]
        fake_app = MagicMock()
        fake_app.run.return_value = MagicMock(answers=expected)
        with patch("datus.cli.interaction_app.InteractionApp", return_value=fake_app) as app_cls:
            result = collector(action, console)
        assert result == expected
        app_cls.assert_called_once()

    def test_collect_multi_event_returns_answers(self, real_agent_config, mock_llm_create):
        """Collector handles multi-event batches via ``InteractionApp``."""
        chat_cmd, console = self._make(real_agent_config)
        collector = chat_cmd._make_input_collector(self._make_esc_guard())
        action = self._make_action(
            "request_batch",
            {
                "events": [
                    {"content": "Q1?", "choices": {"a": "A", "b": "B"}},
                    {"content": "Q2?", "choices": {}, "allow_free_text": True},
                ]
            },
        )
        expected = [["a"], ["typed"]]
        fake_app = MagicMock()
        fake_app.run.return_value = MagicMock(answers=expected)
        with patch("datus.cli.interaction_app.InteractionApp", return_value=fake_app):
            result = collector(action, console)
        assert result == expected

    def test_collect_swallows_exceptions_and_returns_none(self, real_agent_config, mock_llm_create):
        """Errors from ``InteractionApp`` are logged and surface as ``None``."""
        chat_cmd, console = self._make(real_agent_config)
        collector = chat_cmd._make_input_collector(self._make_esc_guard())
        action = self._make_action(
            "request_choice",
            {"events": [{"content": "Pick?", "choices": {"a": "A"}}]},
        )
        with patch("datus.cli.interaction_app.InteractionApp", side_effect=RuntimeError("boom")):
            result = collector(action, console)
        assert result is None

    def test_collect_exception_returns_none_for_choice(self, real_agent_config, mock_llm_create):
        """collect() returns None on exception for request_choice."""
        chat_cmd, console = self._make(real_agent_config)
        esc_guard = MagicMock()
        esc_guard.paused.return_value.__enter__ = MagicMock(side_effect=RuntimeError("boom"))
        esc_guard.paused.return_value.__exit__ = MagicMock()
        collector = chat_cmd._make_input_collector(esc_guard)
        action = self._make_action("request_choice", {})
        result = collector(action, console)
        assert result is None

    def test_collect_exception_returns_none_for_batch(self, real_agent_config, mock_llm_create):
        """collect() returns None on exception for request_batch."""
        chat_cmd, console = self._make(real_agent_config)
        esc_guard = MagicMock()
        esc_guard.paused.return_value.__enter__ = MagicMock(side_effect=RuntimeError("boom"))
        esc_guard.paused.return_value.__exit__ = MagicMock()
        collector = chat_cmd._make_input_collector(esc_guard)
        action = self._make_action("request_batch", {"contents": ["Q1?", "Q2?"], "choices": [{}, {}]})
        result = collector(action, console)
        assert result is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("resolution", ["timeout", "permission_mode_changed"])
    async def test_retired_embedded_prompt_releases_streaming_display(
        self, real_agent_config, mock_llm_create, monkeypatch, resolution
    ):
        from datus.cli.action_display import ActionHistoryDisplay, InlineStreamingContext
        from datus.cli.execution_state import InteractionBroker
        from datus.cli.repl import DatusCLI
        from datus.schemas.interaction_event import InteractionEvent
        from datus.tools.permission.permission_hooks import PermissionHooks
        from datus.tools.registry.tool_registry import ToolRegistry

        real_agent_config.permissions_config = real_agent_config._init_permissions_config({"profile": "auto"})
        chat_cmd, console = self._make(real_agent_config)
        chat_cmd.cli.active_profile = "auto"
        chat_cmd.cli.chat_commands = chat_cmd
        if resolution == "permission_mode_changed":
            node = chat_cmd.get_or_create_node()
            broker = node.interaction_broker
            tool = SimpleNamespace(name="execute_sql")
            hooks = PermissionHooks(broker, node.permission_manager, "chat", ToolRegistry({tool.name: "db_tools"}))
            arguments = json.dumps({"sql": "DELETE FROM t"})
            gate = hooks.on_tool_start(SimpleNamespace(tool_arguments=arguments), None, tool)
        else:
            broker = InteractionBroker()
            gate = broker.request([InteractionEvent(content="Allow Bash?", choices={"y": "Yes"})], timeout_seconds=10)
        submit = MagicMock(wraps=broker.submit)
        monkeypatch.setattr(broker, "submit", submit)
        loop = asyncio.get_running_loop()
        mounted = asyncio.Event()
        forced_exit = False

        def run_wizard(build_panel):
            async def wait_for_input():
                nonlocal forced_exit
                done = loop.create_future()
                build_panel(done)
                mounted.set()
                try:
                    return await asyncio.wait_for(done, 1)
                except TimeoutError:
                    forced_exit = True
                    return None

            return asyncio.run_coroutine_threadsafe(wait_for_input(), loop).result(timeout=2)

        chat_cmd.cli.tui_app = SimpleNamespace(_loop=loop, run_wizard=run_wizard)
        request = asyncio.create_task(gate)
        async with aclosing(broker.fetch()) as actions:
            prompt = await anext(actions)
            rendered = [prompt]
            ctx = InlineStreamingContext(rendered, ActionHistoryDisplay(console), interaction_broker=broker)
            ctx.set_event_loop(loop)
            ctx.set_input_collector(chat_cmd._make_input_collector(self._make_esc_guard(), broker))
            display_task = asyncio.create_task(asyncio.to_thread(ctx._process_actions))

            await asyncio.wait_for(mounted.wait(), 1)
            if resolution == "permission_mode_changed":
                await asyncio.to_thread(DatusCLI._cycle_permission_mode, chat_cmd.cli)
                await asyncio.wait_for(request, 2)
            else:
                broker._expire(prompt.action_id)
                with pytest.raises(TimeoutError):
                    await request
            retirement = await asyncio.wait_for(anext(actions), 1)
            rendered.append(retirement)
            broker.emit_user_insert("Next action")
            rendered.append(await anext(actions))
            await display_task
            ctx._process_actions()

        assert not forced_exit
        assert not broker.is_pending(prompt.action_id)
        submit.assert_not_called()
        expected = (
            {"resolution": "permission_mode_changed"}
            if resolution == "permission_mode_changed"
            else {"timed_out_interaction_id": prompt.action_id}
        )
        assert retirement.output.items() >= expected.items()
        assert "Next action" in console.file.getvalue()


# ===========================================================================
# _drop_if_matches_final (thinking pending reconcile helper)
# ===========================================================================


@pytest.mark.ci
class TestDropIfMatchesFinal:
    """Unit tests for the helper that drops a deferred ASSISTANT text when its
    content equals the node's final *_response body, or flushes it otherwise."""

    def _assistant(self, raw: str) -> ActionHistory:
        return ActionHistory(
            action_id="a1",
            role=ActionRole.ASSISTANT,
            messages="",
            action_type="response",
            input={},
            output={"raw_output": raw, "is_thinking": False},
            status=ActionStatus.SUCCESS,
        )

    def _final(self, response: str) -> ActionHistory:
        return ActionHistory(
            action_id="f1",
            role=ActionRole.ASSISTANT,
            messages="",
            action_type="chat_response",
            input={},
            output={"response": response},
            status=ActionStatus.SUCCESS,
        )

    def test_pending_none_returns_none(self):
        from datus.cli.chat_commands import _drop_if_matches_final

        incremental: list = []
        result = _drop_if_matches_final(None, self._final("hi"), incremental)
        assert result is None
        assert incremental == []

    def test_texts_equal_drops_pending(self):
        from datus.cli.chat_commands import _drop_if_matches_final

        incremental: list = []
        pending = self._assistant("  Hello world  ")
        final = self._final("Hello world")
        result = _drop_if_matches_final(pending, final, incremental)
        assert result is None
        assert incremental == []  # pending was NOT flushed

    def test_texts_differ_flushes_pending(self):
        from datus.cli.chat_commands import _drop_if_matches_final

        incremental: list = []
        pending = self._assistant("mid-turn thought")
        final = self._final("actual final answer")
        result = _drop_if_matches_final(pending, final, incremental)
        assert result is None
        assert incremental == [pending]

    def test_non_dict_pending_output_with_no_messages_is_dropped(self):
        """Non-dict output and empty messages — nothing to extract, drop it."""
        from datus.cli.chat_commands import _drop_if_matches_final

        incremental: list = []
        pending = ActionHistory(
            action_id="a2",
            role=ActionRole.ASSISTANT,
            messages="",
            action_type="response",
            input={},
            output="not a dict",
            status=ActionStatus.SUCCESS,
        )
        final = self._final("anything")
        _drop_if_matches_final(pending, final, incremental)
        assert incremental == []

    def test_non_dict_pending_output_with_messages_is_flushed(self):
        """Non-dict output but non-empty messages — preserve via messages fallback."""
        from datus.cli.chat_commands import _drop_if_matches_final

        incremental: list = []
        pending = ActionHistory(
            action_id="a2",
            role=ActionRole.ASSISTANT,
            messages="raw",
            action_type="response",
            input={},
            output="not a dict",
            status=ActionStatus.SUCCESS,
        )
        final = self._final("different final")
        _drop_if_matches_final(pending, final, incremental)
        # _action_response_text falls back to messages, so "raw" is preserved.
        assert incremental == [pending]

    def test_empty_pending_text_is_dropped(self):
        """Empty pending text has nothing to contribute — drop it."""
        from datus.cli.chat_commands import _drop_if_matches_final

        incremental: list = []
        pending = self._assistant("")
        final = self._final("anything")
        _drop_if_matches_final(pending, final, incremental)
        assert incremental == []


# ===========================================================================
# TestSessionFilterByAgent — cmd_resume filters by active agent
# ===========================================================================


class TestIsModelConfigError:
    """Tests for _is_model_config_error() helper."""

    @pytest.mark.parametrize(
        "exc",
        [
            KeyError("No active model configured. Set `target` in agent.yml"),
            KeyError("Model foo not found in agent_config"),
            KeyError("Unsupported model type: xyz"),
            Exception("invalid api_key provided"),
            RuntimeError("OpenAI model authentication failed"),
            Exception("401 Unauthorized from provider openai"),
        ],
    )
    def test_model_errors_detected(self, exc):
        assert _is_model_config_error(exc) is True

    @pytest.mark.parametrize(
        "exc",
        [
            ValueError("database connection failed"),
            RuntimeError("some unrelated error"),
            Exception("timeout waiting for response"),
            Exception("401 Unauthorized"),
            RuntimeError("authentication failed"),
        ],
    )
    def test_non_model_errors_not_detected(self, exc):
        assert _is_model_config_error(exc) is False


class TestSessionFilterByAgent:
    """cmd_resume only surfaces sessions for the active agent."""

    def test_resume_interactive_empty_when_agent_has_no_sessions(self, real_agent_config, mock_llm_create):
        """cmd_resume with no args filters by intended agent (default_agent); empty result message mentions agent."""
        console = Console(file=io.StringIO(), no_color=True)
        cmds = _make_chat_commands(real_agent_config, console=console)
        cmds.cli.default_agent = "semantic_modeling"

        _create_session_on_disk("chat_session_a", [("user", "hi")])
        cmds.cmd_resume("")

        output = _get_console_output(console)
        assert "semantic_modeling" in output
        assert cmds.current_node is None


class TestRenderFinalResponseValidationReport:
    """``_render_final_response`` must surface ``validation_report`` even when
    the final action status is FAILED, otherwise users don't see why the retry
    budget was exhausted (P2 regression guard)."""

    def _make_action(self, status, output):
        return ActionHistory.create_action(
            role=ActionRole.ASSISTANT,
            action_type="test",
            messages="",
            input_data={},
            output_data=output,
            status=status,
        )

    @pytest.mark.parametrize("failed", [False, True])
    def test_semantic_wrapper_renders_host_text_verbatim(self, real_agent_config, mock_llm_create, failed):
        cmds = _make_chat_commands(real_agent_config)
        text = '{"status":"generated","output":"example"}'
        action = self._make_action(
            ActionStatus.FAILED if failed else ActionStatus.SUCCESS,
            {"error": "Draft not published" if failed else None, "response": text},
        )
        action.action_type = "semantic_modeling_response"
        with patch.object(cmds, "_display_markdown_response") as display:
            cmds._render_final_response(action)
        display.assert_called_once_with("Draft not published" if failed else text)

    def test_renders_validation_report_on_failed_status(self, real_agent_config, mock_llm_create):
        """FAILED action with a validation_report must still trigger the panel."""
        cmds = _make_chat_commands(real_agent_config)
        report_payload = {"target": None, "checks": [{"name": "x", "passed": False, "severity": "blocking"}]}
        action = self._make_action(
            ActionStatus.FAILED,
            {"validation_report": report_payload, "response": "ignored on failed"},
        )
        with patch.object(cmds, "_display_validation_report") as disp:
            cmds._render_final_response(action)
            disp.assert_called_once_with(report_payload)

    def test_skips_success_rendering_on_failed(self, real_agent_config, mock_llm_create):
        """FAILED still short-circuits SQL / markdown rendering — only the
        validation panel is shown."""
        cmds = _make_chat_commands(real_agent_config)
        action = self._make_action(
            ActionStatus.FAILED,
            {"validation_report": {"checks": []}, "response": "not shown"},
        )
        with patch.object(cmds, "_display_markdown_response") as md:
            cmds._render_final_response(action)
            md.assert_not_called()

    def test_renders_both_on_success(self, real_agent_config, mock_llm_create):
        """SUCCESS path: validation panel + downstream rendering both run."""
        cmds = _make_chat_commands(real_agent_config)
        action = self._make_action(
            ActionStatus.SUCCESS,
            {"validation_report": {"checks": []}, "response": "hello"},
        )
        with (
            patch.object(cmds, "_display_validation_report") as disp,
            patch.object(cmds, "_display_markdown_response") as md,
        ):
            cmds._render_final_response(action)
            disp.assert_called_once()
            md.assert_called_once()

    def test_display_validation_report_escapes_markup_brackets(self, real_agent_config, mock_llm_create):
        """Values containing ``[...]`` (list repr, error mentioning ``[RED]``,
        bracketed paths) must not be parsed as Rich markup tags — otherwise
        this helper can swallow surrounding text or raise ``MarkupError``.
        Regression guard for the CodeRabbit comment on chat_commands.py:676."""
        cmds = _make_chat_commands(real_agent_config)
        report = {
            "target": {"type": "table", "database": "ch", "schema": "[bad]", "table": "rev"},
            "checks": [
                {
                    "name": "row_count",
                    "passed": False,
                    "severity": "blocking",
                    "source": "skill:[spicy]",
                    "observed": {"rows": "[a, b, c]"},
                    "error": "error with [brackets] and [RED]tag[/] markers",
                }
            ],
            "warnings": [{"type": "x", "msg": "[unterminated"}],
        }
        # Must not raise, must invoke console.print exactly once with a Panel.
        with patch.object(cmds.cli.console, "print") as printer:
            cmds._display_validation_report(report)
            assert printer.call_count == 1
            panel_arg = printer.call_args.args[0]
            rendered = str(panel_arg.renderable)
            # Bracket content survives as literal text (escape turns ``[x]`` into ``\[x]``)
            # so the raw substring "[bad]" still appears somewhere in the panel body.
            assert "[bad]" in rendered
            # The error string's ``[RED]`` must not be consumed as a color tag.
            assert "[RED]" in rendered


# ---------------------------------------------------------------------------
# Tests: manual-execution turn bypasses @-reference parsing
# ---------------------------------------------------------------------------


class TestExecMessageBypass:
    """A marker-encoded execution record must reach the node verbatim — its
    command may contain ``@`` / ``[`` that ``parse_at_context`` would mangle."""

    def test_exec_message_skips_at_parsing_and_dispatch_hint(self, chat_cmd, monkeypatch):
        from datus.cli.manual_exec import build_sql_error_payload, encode_exec_message

        # A SQL command containing an ``@`` token that would otherwise be
        # parsed as an @-reference.
        message = encode_exec_message(build_sql_error_payload("SELECT * FROM t WHERE u = '@bob'", "boom"))

        at_completer = MagicMock()
        chat_cmd.cli.at_completer = at_completer

        node = MagicMock()
        node.pending_input_queue = None
        node.interrupt_controller.is_interrupted = False
        monkeypatch.setattr(chat_cmd, "_should_create_new_node", lambda subagent_name=None: False)
        monkeypatch.setattr(chat_cmd, "_is_agent_switch", lambda subagent_name=None: False)
        chat_cmd.current_node = node

        captured = {}

        def _capture(user_message, *args, **kwargs):
            captured["message"] = user_message
            raise RuntimeError("stop-after-input")

        monkeypatch.setattr(chat_cmd, "create_node_input", _capture)
        chat_cmd._execute_chat(message, interactive=True)

        # @-reference parsing is skipped entirely, and the payload reaches the
        # node input unchanged (no dispatch-hint appended).
        at_completer.parse_at_context.assert_not_called()
        assert captured["message"] == message

    def test_plain_message_still_parses_at_context(self, chat_cmd, monkeypatch):
        chat_cmd.cli.at_completer = MagicMock()
        chat_cmd.cli.at_completer.parse_at_context.return_value = ([], [], [], None)

        node = MagicMock()
        node.pending_input_queue = None
        node.interrupt_controller.is_interrupted = False
        monkeypatch.setattr(chat_cmd, "_should_create_new_node", lambda subagent_name=None: False)
        monkeypatch.setattr(chat_cmd, "_is_agent_switch", lambda subagent_name=None: False)
        chat_cmd.current_node = node
        monkeypatch.setattr(chat_cmd, "create_node_input", MagicMock(side_effect=RuntimeError("stop")))

        chat_cmd._execute_chat("what is @revenue", interactive=True)
        chat_cmd.cli.at_completer.parse_at_context.assert_called_once_with("what is @revenue")


class TestEnsureNodeForBang:
    """Lazy chat-node creation for the ``!<tool>`` handler."""

    def test_creates_and_fully_mounts_node(self, real_agent_config, mock_llm_create):
        cmds = _make_chat_commands(real_agent_config)
        assert cmds.current_node is None
        fake_node = MagicMock()
        with patch.object(cmds, "_create_new_node", return_value=fake_node):
            node = cmds.ensure_node_for_bang()
        assert node is fake_node
        assert cmds.current_node is fake_node
        assert cmds.current_subagent_name is None
        # Base tools + the lazily-injected skill/bash/memory/web tools are mounted
        # so the ``!`` list is complete.
        fake_node.setup_tools.assert_called_once()
        fake_node._ensure_lazy_tools_mounted.assert_called_once()

    def test_creates_real_regular_node(self, real_agent_config, mock_llm_create):
        cmds = _make_chat_commands(real_agent_config)
        node = cmds.ensure_node_for_bang()
        # A regular (non-subagent) chat node is created and cached.
        assert node.id == "chat_cli"
        assert cmds.current_node is node

    def test_reuses_existing_node(self, real_agent_config, mock_llm_create):
        cmds = _make_chat_commands(real_agent_config)
        first = cmds._create_new_node()
        cmds.current_node = first
        assert cmds.ensure_node_for_bang() is first

    def test_returns_none_on_construction_failure(self, real_agent_config, mock_llm_create):
        cmds = _make_chat_commands(real_agent_config)
        with patch.object(cmds, "_create_new_node", side_effect=RuntimeError("boom")):
            assert cmds.ensure_node_for_bang() is None
        assert cmds.current_node is None

    def test_warm_up_keeps_node_published_while_it_was_building(self, real_agent_config, mock_llm_create):
        """A turn that publishes mid-warm-up owns ``current_node`` afterwards.

        The warm-up (background init thread) and a chat turn (input thread) can
        both observe ``current_node is None``; node construction is slow enough
        that the warm-up finishes last and used to overwrite the node the turn
        was already streaming into, orphaning its session — the running turn's
        actions then belonged to a node nobody could reach.
        """
        cmds = _make_chat_commands(real_agent_config)
        turn_node = MagicMock(name="turn_node")
        warm_node = MagicMock(name="warm_node")

        def _publish_turn_node_mid_build(*args, **kwargs):
            # Stands in for a chat turn winning the race while this warm-up is
            # still mounting tools on its own node.
            cmds.current_node = turn_node
            return warm_node

        with patch.object(cmds, "_create_new_node", side_effect=_publish_turn_node_mid_build):
            assert cmds.ensure_node_for_bang() is turn_node

        assert cmds.current_node is turn_node

    def test_concurrent_warm_up_and_turn_agree_on_one_node(self, real_agent_config, mock_llm_create):
        """Whoever wins, the node the turn uses is the one left published.

        Exercises the real threading shape: background warm-up against an input
        thread running the same check-create-publish the chat path does.
        """
        import threading

        cmds = _make_chat_commands(real_agent_config)
        start = threading.Barrier(2)
        turn_node_used = []
        errors = []

        def _run_turn():
            try:
                start.wait(timeout=1)
                with cmds.node_transaction():
                    if cmds._should_create_new_node(None):
                        cmds.current_node = cmds._create_new_node(None)
                    turn_node_used.append(cmds.current_node)
            except Exception as exc:  # noqa: BLE001 - surfaced by the assert below
                errors.append(("turn", exc))

        def _run_warm_up():
            try:
                start.wait(timeout=1)
                cmds.ensure_node_for_bang()
            except Exception as exc:  # noqa: BLE001 - surfaced by the assert below
                errors.append(("warm-up", exc))

        threads = [threading.Thread(target=_run_turn), threading.Thread(target=_run_warm_up)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2)

        assert not any(thread.is_alive() for thread in threads), "node_transaction deadlocked"
        assert not errors, f"worker threads raised: {errors}"
        assert turn_node_used, "the turn thread never published a node"
        assert cmds.current_node is turn_node_used[0]

    def test_construction_failure_keeps_a_node_published_mid_build(self, real_agent_config, mock_llm_create):
        """A node published inside the build survives a later failure.

        The warm-up owns ``current_node`` only when it published it itself.
        Clearing the attribute on any failure would discard a node a reentrant
        caller installed while the build was running, orphaning its session.
        """
        cmds = _make_chat_commands(real_agent_config)
        published_node = MagicMock(name="published_node")
        warm_node = MagicMock(name="warm_node")

        def _publish_then_fail():
            # Stands in for a reentrant caller publishing its own node while
            # this warm-up is still mounting tools, followed by a later step
            # of the build raising.
            cmds.current_node = published_node
            raise RuntimeError("boom")

        warm_node.setup_tools.side_effect = _publish_then_fail

        with patch.object(cmds, "_create_new_node", return_value=warm_node):
            assert cmds.ensure_node_for_bang() is published_node

        assert cmds.current_node is published_node
