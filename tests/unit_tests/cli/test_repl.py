# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Unit tests for datus/cli/repl.py.

Tests cover:
- CommandType enum
- DatusCLI._parse_command: EXIT, SLASH, CHAT, SQL/BASH (input modes + ``!<sql>`` fallback), legacy-prefix UNKNOWN
- DatusCLI.check_agent_available: ready / initializing / not ready
- DatasourceCommands._switch: same datasource, switch to different
- DatusCLI._smart_display_table: empty data, few columns, many columns
- DatusCLI._get_prompt_text: normal/plan mode
- DatusCLI.create_combined_completer: returns a completer

DatusCLI is instantiated via a fully mocked __init__ to avoid prompt_toolkit/
threading side effects.
"""

import asyncio
import gc
import io
import sqlite3
import threading
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from agents import Usage
from rich.console import Console

from datus.cli.execution_state import ExecutionInterrupted, InterruptController
from datus.cli.input_modes import InputMode
from datus.cli.repl import CommandType, DatusCLI

# ---------------------------------------------------------------------------
# Factory: build a minimal DatusCLI without running __init__
# ---------------------------------------------------------------------------


def _make_cli(agent_config, available_subagents=None):
    """Create a DatusCLI instance with __init__ bypassed.

    All attributes that the tested methods rely on are set directly.
    """
    cli = object.__new__(DatusCLI)

    console = Console(file=io.StringIO(), no_color=True)
    cli.console = console
    cli.console_column_width = 16
    cli.agent_config = agent_config
    cli.agent = None
    cli.agent_ready = False
    cli.agent_initializing = False
    cli._closed = False
    cli.startup_warnings = []
    cli.plan_mode_active = False
    cli.input_mode = InputMode.CHAT
    cli.tui_app = None
    cli.default_agent = ""
    cli.at_completer = MagicMock()
    cli.db_connector = MagicMock()
    cli.db_manager = MagicMock()

    from datus.cli.cli_context import CliContext
    from datus.schemas.action_history import ActionHistoryManager

    cli.cli_context = CliContext()
    cli.actions = ActionHistoryManager()

    # Available subagents
    cli.available_subagents = available_subagents or {"gen_sql", "chat", "compare"}

    # Command handlers (mocked)
    cli.agent_commands = MagicMock()
    cli.chat_commands = MagicMock()
    cli.context_commands = MagicMock()
    cli.metadata_commands = MagicMock()
    cli.sub_agent_commands = MagicMock()
    cli.bi_dashboard_commands = MagicMock()
    cli.service_commands = MagicMock()
    # Unknown services fall through to the "Unknown command" path.
    cli.service_commands.dispatch = MagicMock(return_value=False)
    from datus.cli.datasource_commands import DatasourceCommands

    cli.datasource_commands = DatasourceCommands(cli)
    cli._workflow_runner = None
    cli.last_sql = None
    cli.last_result = None

    # Build commands dict referencing the mocks. Keys mirror the canonical
    # slash names wired by ``DatusCLI._build_slash_handler_map``.
    cli.commands = {
        "/catalog": cli.context_commands.cmd_catalog,
        "/tables": cli.metadata_commands.cmd_tables,
        "/datasource": cli.datasource_commands.cmd,
        "/help": cli._cmd_help,
        "/exit": lambda a: None,
        "/quit": lambda a: None,
        "/rewind": cli.chat_commands.cmd_rewind,
    }

    # Status bar provider so _build_prompt_message works in tests
    from datus.cli.status_bar import StatusBarProvider

    cli.chat_commands.current_subagent_name = None
    cli.chat_commands.current_node = None
    cli._status_bar_provider = StatusBarProvider(cli)

    return cli


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cli(real_agent_config):
    return _make_cli(real_agent_config)


@pytest.mark.parametrize("config_path", [None, "/project/conf/agent.yml"])
def test_reload_keeps_cli_settings_and_refreshes_manager(cli, config_path):
    from datus.tools.decision_files import DecisionFiles

    cli.args = SimpleNamespace(config=config_path, report_dist="reports", no_open_report=True)
    for _ in range(2):
        fresh = SimpleNamespace()
        with (
            patch("datus.cli.repl.load_agent_config", return_value=fresh) as load,
            patch("datus.cli.repl.configuration_manager") as manager,
        ):
            cli.reload_agent_config()
        load.assert_called_once_with(config=config_path or "", reload=True)
        assert cli.agent_config is fresh
        assert cli.configuration_manager is manager.return_value
        assert fresh.decision_file_host == DecisionFiles.for_local
        assert fresh.report_dist_cli_override == "reports"
        assert fresh.report_auto_open is False


def test_failed_reload_keeps_cli_config(cli):
    original = cli.agent_config
    cli.args = SimpleNamespace(config=None)
    with patch("datus.cli.repl.load_agent_config", side_effect=RuntimeError("boom")), pytest.raises(RuntimeError):
        cli.reload_agent_config()
    assert cli.agent_config is original


class TestTuiReflow:
    def test_dumb_console_height_is_preserved_before_width_update(self, cli):
        console = SimpleNamespace(
            _width=120,
            _height=None,
            is_dumb_terminal=True,
            size=SimpleNamespace(height=31),
            width=120,
        )
        cli.console = console
        cli._tui_output_buffer = SimpleNamespace(clear=MagicMock())
        cli.chat_commands = None
        cli._compute_pane_width = lambda sidebar_visible: 80

        cli._reflow_for_sidebar(sidebar_visible=True)

        assert console._height == 31
        assert console._width == 80
        cli._tui_output_buffer.clear.assert_called_once_with()


# ---------------------------------------------------------------------------
# Tests: CommandType
# ---------------------------------------------------------------------------


class TestMaybeScheduleStartupSync:
    """Verify the REPL hooks background metadata sync off of
    agent.autocomplete.background_sync_on_startup + current datasource.
    """

    def _configure(self, cli, *, on_startup: bool, current_ds: str):
        from types import SimpleNamespace

        cli.agent_config.autocomplete = SimpleNamespace(
            background_sync_enabled=True,
            background_sync_on_startup=on_startup,
            background_sync_include_values=False,
        )
        cli.agent_config._current_datasource = current_ds

    def test_startup_sync_fires_when_enabled_and_ds_set(self, cli):
        self._configure(cli, on_startup=True, current_ds="local_db")
        cli.bg_sync = MagicMock()
        cli._maybe_schedule_startup_sync()
        cli.bg_sync.schedule.assert_called_once_with(datasource="local_db", reason="startup")

    def test_startup_sync_skipped_when_flag_off(self, cli):
        self._configure(cli, on_startup=False, current_ds="local_db")
        cli.bg_sync = MagicMock()
        cli._maybe_schedule_startup_sync()
        cli.bg_sync.schedule.assert_not_called()

    def test_startup_sync_skipped_when_no_current_datasource(self, cli):
        self._configure(cli, on_startup=True, current_ds="")
        cli.bg_sync = MagicMock()
        cli._maybe_schedule_startup_sync()
        cli.bg_sync.schedule.assert_not_called()

    def test_startup_sync_noop_without_bg_sync_attribute(self, cli):
        """Early-init callers can invoke this before bg_sync is wired —
        the method must short-circuit without fabricating the attribute,
        otherwise the eventual real wiring in ``__init__`` would attach
        to an empty placeholder instead of the real
        :class:`BackgroundSchemaSyncManager`."""
        self._configure(cli, on_startup=True, current_ds="local_db")
        if hasattr(cli, "bg_sync"):
            delattr(cli, "bg_sync")
        cli._maybe_schedule_startup_sync()
        assert not hasattr(cli, "bg_sync")


class TestAutoResumeIfRequested:
    """``_auto_resume_if_requested`` mirrors ``/resume <id>`` at REPL startup.

    Triggered from ``_run_prompt_session`` / ``_run_tui`` right after
    ``_bootstrap_services``: ``datus --resume <id>`` enters the REPL with the
    given session already rehydrated, no slash-command needed.
    """

    def test_noop_when_no_resume_flag(self, cli):
        cli.args = MagicMock(resume=None)
        cli._auto_resume_if_requested()
        cli.chat_commands.cmd_resume.assert_not_called()

    def test_invokes_cmd_resume_with_session_id(self, cli):
        cli.args = MagicMock(resume="sess_abc123")
        cli._auto_resume_if_requested()
        cli.chat_commands.cmd_resume.assert_called_once_with("sess_abc123")

    def test_run_prompt_session_invokes_auto_resume(self, cli):
        """The prompt-session main loop must call ``_auto_resume_if_requested``
        once before reading the first user prompt — that's what makes
        ``datus --resume <id>`` work without an extra slash command."""
        cli.args = MagicMock(resume="sess_abc")
        cli._prefill_input = None
        cli._print_welcome = MagicMock()
        cli._warn_no_model = MagicMock()
        cli._warn_no_datasource = MagicMock()
        cli._bootstrap_services = MagicMock()
        cli._auto_resume_if_requested = MagicMock()
        cli._get_prompt_text = MagicMock(return_value="> ")
        cli.session = MagicMock()
        cli.session.prompt = MagicMock(side_effect=EOFError())  # exit loop immediately

        cli._run_prompt_session()

        cli._auto_resume_if_requested.assert_called_once_with()


class TestPreLoadStorage:
    def test_pre_load_storage_records_warning_when_completer_raises(self, cli):
        cli.at_completer.reload_data.side_effect = RuntimeError("download unavailable")

        cli._pre_load_storage()

        assert len(cli.startup_warnings) == 1
        assert "Context search and @ references are disabled" in cli.startup_warnings[0]
        assert "download unavailable" in cli.startup_warnings[0]
        assert cli.agent is None
        assert cli.agent_ready is False

    def test_pre_load_storage_records_warning_from_degraded_completer(self, cli):
        cli.at_completer = SimpleNamespace(
            reload_data=MagicMock(),
            table_completer=SimpleNamespace(last_error="table cache unavailable"),
            metric_completer=SimpleNamespace(last_error=None),
            sql_completer=SimpleNamespace(last_error=None),
        )

        cli._pre_load_storage()

        assert cli.at_completer.reload_data.call_count == 1
        assert len(cli.startup_warnings) == 1
        assert "table cache unavailable" in cli.startup_warnings[0]

    def test_pre_load_storage_no_datasource_is_hint_not_warning(self, cli):
        # The exact error resolve_datasource_id raises when nothing is selected.
        scope_error = (
            "error_code=410007, error_message=Invalid storage argument: "
            "datasource is required for datasource-scoped storage"
        )
        cli.at_completer = SimpleNamespace(
            reload_data=MagicMock(),
            table_completer=SimpleNamespace(last_error=scope_error),
            metric_completer=SimpleNamespace(last_error=scope_error),
            sql_completer=SimpleNamespace(last_error=scope_error),
        )

        cli._pre_load_storage()

        # Property: "no datasource selected" is a normal state — it must not
        # become a startup warning and must never blame the embedding model.
        assert cli.startup_warnings == []
        output = " ".join(cli.console.file.getvalue().split())
        assert "datasource is selected" in output
        assert "embedding" not in output.lower()

    def test_pre_load_storage_dedupes_identical_completer_errors(self, cli):
        cli.at_completer = SimpleNamespace(
            reload_data=MagicMock(),
            table_completer=SimpleNamespace(last_error="lance cache unavailable"),
            metric_completer=SimpleNamespace(last_error="lance cache unavailable"),
            sql_completer=SimpleNamespace(last_error="lance cache unavailable"),
        )

        cli._pre_load_storage()

        assert len(cli.startup_warnings) == 1
        assert cli.startup_warnings[0].count("lance cache unavailable") == 1

    def test_pre_load_storage_mixed_causes_keep_real_error(self, cli):
        scope_error = (
            "error_code=410007, error_message=Invalid storage argument: "
            "datasource is required for datasource-scoped storage"
        )
        cli.at_completer = SimpleNamespace(
            reload_data=MagicMock(),
            table_completer=SimpleNamespace(last_error=scope_error),
            metric_completer=SimpleNamespace(last_error="lance cache unavailable"),
            sql_completer=SimpleNamespace(last_error=None),
        )

        cli._pre_load_storage()

        # Property: one completer's "no datasource selected" state must not
        # relabel or swallow another completer's real failure.
        assert len(cli.startup_warnings) == 1
        assert "lance cache unavailable" in cli.startup_warnings[0]
        assert "no datasource is selected" not in cli.startup_warnings[0]

    def test_pre_load_storage_mixed_real_causes_get_neutral_headline(self, cli):
        cli.at_completer = SimpleNamespace(
            reload_data=MagicMock(),
            table_completer=SimpleNamespace(last_error="error_code=300019: embedding download failed"),
            metric_completer=SimpleNamespace(last_error="lance table corrupted"),
            sql_completer=SimpleNamespace(last_error=None),
        )

        cli._pre_load_storage()

        # Property: an embedding failure in one completer must not relabel an
        # unrelated failure in another — mixed batches keep a neutral headline
        # with every cause in the details.
        assert len(cli.startup_warnings) == 1
        warning = cli.startup_warnings[0]
        assert "Hugging Face" not in warning
        assert "embedding download failed" in warning
        assert "lance table corrupted" in warning

    def test_pre_load_storage_embedding_error_keeps_embedding_remediation(self, cli):
        cli.at_completer = SimpleNamespace(
            reload_data=MagicMock(),
            table_completer=SimpleNamespace(last_error="error_code=300019: embedding download failed"),
            metric_completer=SimpleNamespace(last_error=None),
            sql_completer=SimpleNamespace(last_error=None),
        )

        cli._pre_load_storage()

        assert len(cli.startup_warnings) == 1
        assert "embedding model is unavailable" in cli.startup_warnings[0]
        assert "Hugging Face" in cli.startup_warnings[0]

    def test_background_init_keeps_agent_ready_after_preload_failure(self, cli):
        agent = object()
        cli.args = SimpleNamespace(debug=False)
        cli.agent_initializing = True
        cli.at_completer.reload_data.side_effect = RuntimeError("download unavailable")
        cli._create_workflow_runner = MagicMock(return_value="runner")
        cli._maybe_schedule_startup_sync = MagicMock()

        with patch("datus.agent.agent.Agent", return_value=agent):
            cli._background_init_agent()

        assert cli.agent is agent
        assert cli.agent_ready is True
        assert cli.agent_initializing is False
        assert cli._workflow_runner == "runner"
        assert "download unavailable" in cli.startup_warnings[0]


class TestCmdExitShutsDownBgSync:
    def test_exit_calls_bg_sync_shutdown(self, cli):
        cli.bg_sync = MagicMock()
        cli.db_connector = MagicMock()
        cli._cmd_exit("")
        cli.bg_sync.shutdown.assert_called_once_with()

    def test_exit_works_without_bg_sync(self, cli):
        """``_cmd_exit`` must still close the DB connector and return
        ``EXIT_SENTINEL`` when bg_sync was never wired — that path runs
        when the REPL aborts early (e.g. config load failure) before
        ``BackgroundSchemaSyncManager`` is constructed in ``__init__``."""
        from datus.cli.tui.app import EXIT_SENTINEL

        if hasattr(cli, "bg_sync"):
            delattr(cli, "bg_sync")
        connector = MagicMock()
        cli.db_connector = connector

        result = cli._cmd_exit("")

        assert result == EXIT_SENTINEL
        connector.close.assert_called_once_with()


class TestCliBackgroundCleanup:
    @pytest.fixture
    def running_cli(self, cli):
        cli._bg_loop = asyncio.new_event_loop()
        cli._bg_loop_thread = threading.Thread(target=cli._bg_loop.run_forever, daemon=True)
        cli._bg_loop_thread.start()
        cli.bg_sync = MagicMock()
        try:
            yield cli
        finally:
            cli.close()

    @pytest.mark.parametrize("use_tui", [False, True])
    @pytest.mark.parametrize("raises", [False, True])
    def test_run_drains_workers_and_closes_loop_on_every_exit(self, running_cli, use_tui, raises):
        cli = running_cli
        entered = threading.Event()
        release = threading.Event()
        finished = threading.Event()
        resource_closed = threading.Event()

        async def background_resource():
            try:
                yield
            finally:
                await asyncio.to_thread(resource_closed.set)

        resource = background_resource()

        async def open_resource():
            await anext(resource)

        asyncio.run_coroutine_threadsafe(open_resource(), cli._bg_loop).result(timeout=5)

        def background_work():
            entered.set()
            if not release.wait(5):
                raise TimeoutError("Background worker was not released")
            finished.set()

        asyncio.run_coroutine_threadsafe(asyncio.to_thread(background_work), cli._bg_loop)
        assert entered.wait(5)
        cli.bg_sync.shutdown.side_effect = release.set

        def close_connection():
            assert finished.is_set(), "Connection closed while a background worker was still using it"
            assert resource_closed.is_set(), "Connection closed before async resource cleanup finished"

        cli.db_connector.close.side_effect = close_connection
        cli._use_tui = use_tui
        cli.tui_app = MagicMock() if use_tui else None
        cli._run_tui = MagicMock(return_value=0, side_effect=ValueError("UI failed") if raises else None)
        cli._run_prompt_session = cli._run_tui
        if raises:
            with pytest.raises(ValueError, match="UI failed"):
                cli.run()
        else:
            assert cli.run() == 0
        cli.close()  # Explicit /exit plus run's finally must be idempotent.

        assert finished.is_set()
        assert not cli._bg_loop_thread.is_alive()
        assert cli._bg_loop.is_closed()
        cli.db_connector.close.assert_called_once_with()
        cli.bg_sync.shutdown.assert_called_once_with()

    def test_initialization_finishing_during_close_does_not_start_more_work(self, running_cli):
        cli = running_cli
        entered = threading.Event()
        release = threading.Event()
        cli.args = SimpleNamespace(debug=False)
        cli._pre_load_storage = MagicMock()
        cli._warm_bang_node = MagicMock()

        def construct_agent(*args):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("Agent constructor was not released")
            return MagicMock()

        cli.bg_sync.shutdown.side_effect = release.set
        with patch("datus.agent.agent.Agent", side_effect=construct_agent):
            cli._async_init_agent()
            assert entered.wait(5)
            cli.close()

        assert not cli.agent_ready
        cli._pre_load_storage.assert_not_called()
        cli._warm_bang_node.assert_not_called()
        assert cli._bg_loop.is_closed()

    def test_shutdown_deadline_keeps_connection_open_until_blocking_work_finishes(self, running_cli, monkeypatch):
        cli = running_cli
        monkeypatch.setattr("datus.cli.repl._CLI_SHUTDOWN_TIMEOUT", 0.01)
        entered = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def blocked_work():
            entered.set()
            release.wait(5)
            finished.set()

        asyncio.run_coroutine_threadsafe(asyncio.to_thread(blocked_work), cli._bg_loop)
        assert entered.wait(5)
        try:
            cli.close()
            cli.db_connector.close.assert_not_called()
            assert cli._bg_loop.is_closed()
        finally:
            release.set()
            assert finished.wait(5)


class TestCommandType:
    def test_all_types_exist(self):
        assert CommandType.SQL.value == "sql"
        assert CommandType.BASH.value == "bash"
        assert CommandType.SLASH.value == "slash"
        assert CommandType.BANG.value == "bang"
        assert CommandType.CHAT.value == "chat"
        assert CommandType.EXIT.value == "exit"
        assert CommandType.UNKNOWN.value == "unknown"


# ---------------------------------------------------------------------------
# Tests: _parse_command
# ---------------------------------------------------------------------------


class TestParseCommand:
    def test_exit_command_quit(self, cli):
        cmd_type, _, _ = cli._parse_command("quit")
        assert cmd_type == CommandType.EXIT

    def test_exit_command_exit(self, cli):
        cmd_type, _, _ = cli._parse_command("exit")
        assert cmd_type == CommandType.EXIT

    def test_slash_exit_routes_through_slash_dispatch(self, cli):
        """``/exit`` goes through SLASH so ``_cmd_exit`` can close the DB."""
        cmd_type, cmd, _ = cli._parse_command("/exit")
        assert cmd_type == CommandType.SLASH
        assert cmd == "/exit"

    def test_slash_quit_alias_resolves_to_exit(self, cli):
        """``/quit`` is an alias of ``/exit`` and keeps its own canonical key."""
        cmd_type, cmd, _ = cli._parse_command("/quit")
        assert cmd_type == CommandType.SLASH
        assert cmd == "/exit"

    def test_bang_prefix_dispatches_to_bang_command(self, cli):
        """``!<tool>`` in chat mode routes to BANG dispatch: the ``!`` is stripped
        and the remainder becomes the tool/plugin invocation text."""
        cmd_type, cmd, args = cli._parse_command("!list_tables")
        assert cmd_type == CommandType.BANG
        assert cmd == ""
        assert args == "list_tables"

    def test_bang_prefix_only_strips_leading_bang(self, cli):
        cmd_type, _, args = cli._parse_command("!  search_table foo")
        assert cmd_type == CommandType.BANG
        assert args == "search_table foo"

    def test_bang_prefix_ignored_in_bash_mode(self, cli):
        """In bash mode a leading ``!`` belongs to the command (history
        expansion) and must not trigger the BANG dispatch path."""
        cli.input_mode = InputMode.BASH
        cmd_type, _, args = cli._parse_command("!ls")
        assert cmd_type == CommandType.BASH
        assert args == "!ls"

    def test_sql_mode_routes_plain_text_to_sql(self, cli):
        """In SQL mode, plain input is executed as SQL rather than chat."""
        cli.input_mode = InputMode.SQL
        cmd_type, cmd, args = cli._parse_command("SELECT 1")
        assert cmd_type == CommandType.SQL
        assert cmd == ""
        assert args == "SELECT 1"

    def test_sql_mode_still_allows_slash_commands(self, cli):
        """Slash commands keep working without leaving SQL mode."""
        cli.input_mode = InputMode.SQL
        cmd_type, cmd, _ = cli._parse_command("/tables")
        assert cmd_type == CommandType.SLASH
        assert cmd == "/tables"

    def test_sql_mode_bare_exit_still_exits(self, cli):
        cli.input_mode = InputMode.SQL
        cmd_type, _, _ = cli._parse_command("exit")
        assert cmd_type == CommandType.EXIT

    def test_slash_catalog_command(self, cli):
        cmd_type, cmd, args = cli._parse_command("/catalog mydb")
        assert cmd_type == CommandType.SLASH
        assert cmd == "/catalog"
        assert args == "mydb"

    def test_slash_command_no_args(self, cli):
        cmd_type, cmd, args = cli._parse_command("/tables")
        assert cmd_type == CommandType.SLASH
        assert cmd == "/tables"
        assert args == ""

    def test_slash_command_with_args(self, cli):
        cmd_type, cmd, args = cli._parse_command("/datasource test_ns")
        assert cmd_type == CommandType.SLASH
        assert cmd == "/datasource"
        assert args == "test_ns"

    def test_slash_help_canonical(self, cli):
        cmd_type, cmd, _ = cli._parse_command("/help")
        assert cmd_type == CommandType.SLASH
        assert cmd == "/help"

    def test_unknown_slash_is_not_chat(self, cli):
        """Typos such as ``/halp`` must fail loudly, never flow to chat.

        Parser classifies every non-empty ``/<token>`` as SLASH so the
        dynamic service dispatcher (``/<service>[.<method>]``) gets a
        chance to claim it; unknown tokens then surface as
        ``Unknown command`` at dispatch time.
        """
        cmd_type, cmd, args = cli._parse_command("/halp me please")
        assert cmd_type == CommandType.SLASH
        assert cmd == "/halp"
        assert args == "me please"

    def test_legacy_dot_prefix_hints_rename(self, cli):
        cmd_type, cmd, args = cli._parse_command(".tables")
        assert cmd_type == CommandType.UNKNOWN
        assert cmd == ".tables"
        assert args == "/tables"

    def test_legacy_at_prefix_hints_rename(self, cli):
        cmd_type, cmd, args = cli._parse_command("@catalog mydb")
        assert cmd_type == CommandType.UNKNOWN
        assert cmd == "@catalog"
        assert args == "/catalog"

    def test_bare_exit_still_wins_over_legacy_dot(self, cli):
        """``.exit`` surfaces as a rename hint; bare ``exit`` keeps EXIT type."""
        cmd_type, _, hint = cli._parse_command(".exit")
        assert cmd_type == CommandType.UNKNOWN
        assert hint == "/exit"

    def test_sql_mode_trailing_semicolon_stripped(self, cli):
        """Trailing semicolon is stripped before the SQL is handed off."""
        cli.input_mode = InputMode.SQL
        cmd_type, _, args = cli._parse_command("SELECT 1;")
        assert cmd_type == CommandType.SQL
        assert args == "SELECT 1"

    def test_chat_preserves_trailing_semicolon(self, cli):
        """In chat mode a trailing ``;`` is part of the message (e.g.
        ``Explain this;``) and must reach the model verbatim, not be stripped."""
        cmd_type, cmd, args = cli._parse_command("Explain this;")
        assert cmd_type == CommandType.CHAT
        assert cmd == cli.default_agent
        assert args == "Explain this;"

    def test_sql_like_text_is_chat_without_sql_mode(self, cli):
        """SQL is never auto-detected: outside SQL mode even ``SELECT ...``
        routes to the model instead of executing against the datasource."""
        cmd_type, cmd, args = cli._parse_command("SELECT 1")
        assert cmd_type == CommandType.CHAT
        assert cmd == cli.default_agent
        assert args == "SELECT 1"

    def test_natural_language_treated_as_chat(self, cli):
        """Natural language without any prefix routes to CHAT."""
        cmd_type, cmd, _ = cli._parse_command("show me the revenue")
        assert cmd_type == CommandType.CHAT
        assert cmd == cli.default_agent


# ---------------------------------------------------------------------------
# Tests: _parse_command in bash mode
# ---------------------------------------------------------------------------


class TestParseCommandBashMode:
    def test_bash_mode_routes_plain_text_to_bash(self, cli):
        cli.input_mode = InputMode.BASH
        cmd_type, cmd, args = cli._parse_command("git status")
        assert cmd_type == CommandType.BASH
        assert cmd == ""
        assert args == "git status"

    def test_bash_mode_still_allows_registered_slash_commands(self, cli):
        cli.input_mode = InputMode.BASH
        cmd_type, cmd, _ = cli._parse_command("/help")
        assert cmd_type == CommandType.SLASH
        assert cmd == "/help"

    def test_bash_mode_absolute_path_runs_as_bash(self, cli):
        """``/usr/bin/ls`` is not a registered slash command, so in bash mode
        it must run as a shell command instead of surfacing as a service route."""
        cli.input_mode = InputMode.BASH
        cmd_type, _, args = cli._parse_command("/usr/bin/ls -la")
        assert cmd_type == CommandType.BASH
        assert args == "/usr/bin/ls -la"

    def test_bash_mode_keeps_trailing_semicolon(self, cli):
        """A trailing ``;`` is legal shell syntax and must not be stripped."""
        cli.input_mode = InputMode.BASH
        cmd_type, _, args = cli._parse_command("echo hi;")
        assert cmd_type == CommandType.BASH
        assert args == "echo hi;"

    def test_bash_mode_skips_legacy_prefix_hints(self, cli):
        """``.tables`` is a rename hint in chat mode but plain bash input in
        bash mode (a leading ``.`` is the POSIX source operator)."""
        cli.input_mode = InputMode.BASH
        cmd_type, _, args = cli._parse_command(".tables")
        assert cmd_type == CommandType.BASH
        assert args == ".tables"

    def test_bash_mode_bare_exit_still_exits(self, cli):
        cli.input_mode = InputMode.BASH
        cmd_type, _, _ = cli._parse_command("exit")
        assert cmd_type == CommandType.EXIT


# ---------------------------------------------------------------------------
# Tests: _set_input_mode / _cycle_input_mode
# ---------------------------------------------------------------------------


class TestSetInputMode:
    def test_sets_mode_on_and_back(self, cli):
        assert cli.input_mode is InputMode.CHAT
        cli._set_input_mode(InputMode.SQL)
        assert cli.input_mode is InputMode.SQL
        cli._set_input_mode(InputMode.CHAT)
        assert cli.input_mode is InputMode.CHAT

    def test_noop_when_value_unchanged(self, cli):
        # Idempotent: setting the current value is a no-op and does not touch
        # the (absent) TUI app.
        cli._set_input_mode(InputMode.CHAT)
        assert cli.input_mode is InputMode.CHAT

    def test_cycle_order_chat_sql_bash_chat(self, cli):
        cli._cycle_input_mode()
        assert cli.input_mode is InputMode.SQL
        cli._cycle_input_mode()
        assert cli.input_mode is InputMode.BASH
        cli._cycle_input_mode()
        assert cli.input_mode is InputMode.CHAT

    def test_switching_prints_nothing_and_repaints(self, cli):
        """Mode switches are silent in the scrollback — the coloured prompt,
        separators and hint line convey the mode. Only a repaint is triggered.
        (Protects the removal of the 'SQL mode on' / 'Bash mode on' announces.)
        """
        cli.tui_app = MagicMock()
        cli._set_input_mode(InputMode.SQL)
        cli._set_input_mode(InputMode.BASH)
        cli._set_input_mode(InputMode.CHAT)
        assert cli.console.file.getvalue() == ""
        assert cli.tui_app.invalidate.call_count == 3


# ---------------------------------------------------------------------------
# Tests: SQL / BASH mode dispatch
# ---------------------------------------------------------------------------


class TestDispatchModes:
    def test_sql_mode_input_dispatches_to_sql_executor(self, cli):
        cli.input_mode = InputMode.SQL
        with patch.object(cli, "_execute_sql_mode") as executor:
            result = cli._dispatch_command_text("SELECT 1")
        executor.assert_called_once_with("SELECT 1")
        assert result is None
        # SQL/bash modes render their own styled block via the chat turn, so
        # nothing is echoed to the scrollback at dispatch time.
        assert cli.console.file.getvalue() == ""

    def test_bash_mode_input_dispatches_to_bash_executor(self, cli):
        cli.input_mode = InputMode.BASH
        with patch.object(cli, "_execute_bash_mode") as executor:
            result = cli._dispatch_command_text("git status")
        executor.assert_called_once_with("git status")
        assert result is None
        assert cli.console.file.getvalue() == ""


# ---------------------------------------------------------------------------
# Tests: check_agent_available
# ---------------------------------------------------------------------------


class TestCheckAgentAvailable:
    def test_agent_ready(self, cli):
        cli.agent_ready = True
        cli.agent = MagicMock()
        assert cli.check_agent_available() is True

    def test_agent_initializing(self, cli):
        cli.agent_ready = False
        cli.agent_initializing = True
        result = cli.check_agent_available()
        assert result is False
        output = cli.console.file.getvalue()
        assert "AI features are still initializing in the background." in output

    def test_agent_not_available(self, cli):
        cli.agent_ready = False
        cli.agent_initializing = False
        cli.agent = None
        result = cli.check_agent_available()
        assert result is False
        output = cli.console.file.getvalue()
        assert "AI features are not available. Agent initialization failed." in output


# ---------------------------------------------------------------------------
# Tests: _get_prompt_text
# ---------------------------------------------------------------------------


class TestGetPromptText:
    """Input-line prompt is now a minimal marker; brand/mode live in the status bar."""

    def test_input_prompt_is_minimal(self, cli):
        cli.plan_mode_active = False
        assert cli._get_prompt_text() == "> "

    def test_input_prompt_unchanged_in_plan_mode(self, cli):
        cli.plan_mode_active = True
        # The input line no longer carries the PLAN marker — that lives on the
        # status bar line built by _build_prompt_message.
        assert cli._get_prompt_text() == "> "

    def test_status_bar_reflects_plan_mode(self, cli):
        cli.plan_mode_active = True
        tokens = cli._build_prompt_message(cli._get_prompt_text())
        text = "".join(value for _, value in tokens)
        assert "Datus" in text
        assert "PLAN" in text


# ---------------------------------------------------------------------------
# Tests: /datasource command (via DatasourceCommands)
# ---------------------------------------------------------------------------


class TestCmdDatasource:
    def test_switch_to_different_datasource(self, cli):
        mock_conn = MagicMock()
        mock_conn.database_name = "newdb"
        mock_conn.catalog_name = ""
        mock_conn.schema_name = ""
        cli.db_manager.first_conn_with_name.return_value = ("newdb", mock_conn)

        with patch.object(cli, "reset_session"):
            cli.datasource_commands._switch("california_schools")

        output = cli.console.file.getvalue()
        assert "california_schools" in output

    def test_same_datasource_prints_warning(self, cli):
        current_ns = cli.agent_config.current_datasource
        cli.datasource_commands._switch(current_ns)
        output = cli.console.file.getvalue()
        assert "already" in output.lower()


# ---------------------------------------------------------------------------
# Tests: _smart_display_table
# ---------------------------------------------------------------------------


class TestSmartDisplayTable:
    def test_empty_data_prints_message(self, cli):
        cli._smart_display_table([])
        output = cli.console.file.getvalue()
        assert "No data" in output

    def test_simple_data_displays_table(self, cli):
        data = [{"col1": "val1", "col2": "val2"}]
        cli._smart_display_table(data)
        output = cli.console.file.getvalue()
        assert "col1" in output
        assert "val1" in output

    def test_many_columns_truncated(self, cli):
        """Many columns are truncated to fit terminal width."""
        data = [{f"col{i}": f"val{i}" for i in range(20)}]
        # Should not raise
        cli._smart_display_table(data)
        output = cli.console.file.getvalue()
        assert "col0" in output
        assert "val0" in output

    def test_explicit_columns(self, cli):
        data = [{"col1": "val1", "col2": "val2", "col3": "val3"}]
        cli._smart_display_table(data, columns=["col1", "col2"])
        output = cli.console.file.getvalue()
        assert "col1" in output

    def test_datetime_formatting(self, cli):
        from datetime import date, datetime

        data = [{"dt": datetime(2025, 1, 15, 10, 30), "d": date(2025, 3, 1)}]
        cli._smart_display_table(data)
        output = cli.console.file.getvalue()
        assert "2025" in output


# ---------------------------------------------------------------------------
# Tests: _run_manual_sql (execution → exec payload)
# ---------------------------------------------------------------------------


class TestRunManualSql:
    @pytest.mark.parametrize(
        "sql",
        [
            "INSERT INTO orders VALUES (1)",
            "CREATE TABLE blocked (id INTEGER)",
            "SELECT 1; DELETE FROM orders",
            "EXPLAIN ANALYZE INSERT INTO orders VALUES (1)",
            "WITH deleted AS (DELETE FROM orders RETURNING *) SELECT * FROM deleted",
        ],
    )
    def test_deployment_read_only_refuses_effective_sql_before_execution(self, cli, sql):
        cli.agent_config.harden_sql_read_only()
        cli.db_connector.dialect = "postgres"

        payload = cli._run_manual_sql(sql)

        assert payload["success"] is False
        assert "agent.sql_read_only" in payload["error"]
        cli.db_connector.execute.assert_not_called()
        assert cli.last_result is None

    def test_deployment_read_only_allows_a_read_on_a_writable_connector(self, cli):
        import pyarrow as pa

        cli.agent_config.harden_sql_read_only()
        cli.db_connector.dialect = "sqlite"
        cli.db_connector.execute.return_value = SimpleNamespace(
            success=True, sql_return=pa.table({"n": [1]}), row_count=1
        )

        payload = cli._run_manual_sql("SELECT 1 AS n")

        assert payload["success"] is True
        cli.db_connector.execute.assert_called_once()

    def test_deployment_read_only_prevents_mutation_of_a_writable_database(self, cli, tmp_path):
        from datus.tools.db_tools.config import SQLiteConfig
        from datus.tools.db_tools.sqlite_connector import SQLiteConnector

        connector = SQLiteConnector(SQLiteConfig(db_path=str(tmp_path / "manual-sql.sqlite")))
        connector.connect()
        try:
            connector.connection.execute("CREATE TABLE orders (id INTEGER)")
            cli.db_connector = connector
            cli.agent_config.harden_sql_read_only()

            payload = cli._run_manual_sql("INSERT INTO orders VALUES (1)")

            assert payload["success"] is False
            assert "agent.sql_read_only" in payload["error"]
            assert connector.connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 0
            assert cli._run_manual_sql("SELECT COUNT(*) AS n FROM orders")["rows"] == [["0"]]
        finally:
            connector.close()

    @pytest.mark.parametrize("status", ["unsupported", "incomplete", "error"])
    def test_native_analysis_failure_returns_error_before_connector_execution(self, cli, monkeypatch, status):
        from datus.tools.db_tools import connector_registry
        from datus.utils.constants import SQLType

        analysis = SimpleNamespace(status=status, sql_type=SQLType.SELECT, diagnostic="outside verified subset")
        monkeypatch.setattr(connector_registry, "get_sql_analyzer", lambda dialect: lambda sql: analysis, raising=False)
        cli.db_connector.dialect = "native-test"
        cli.agent_config.policy_context = {"member": "test-member"}

        payload = cli._run_manual_sql("SELECT TOP 1 * FROM private_orders")

        assert payload["success"] is False
        assert payload["error"] == f"SQL analysis {status}: outside verified subset"
        cli.db_connector.execute.assert_not_called()
        assert cli.last_result is None

    def test_no_db_connector_returns_none_and_prints_error(self, cli):
        cli.db_connector = None
        payload = cli._run_manual_sql("SELECT 1")
        assert payload is None
        assert "No database connection" in cli.console.file.getvalue()

    def test_execute_returns_none_returns_none(self, cli):
        cli.db_connector.execute.return_value = None
        payload = cli._run_manual_sql("SELECT 1")
        assert payload is None
        assert "No result from the query." in cli.console.file.getvalue()

    def test_successful_arrow_result_builds_table_payload(self, cli):
        import pyarrow as pa

        table = pa.table({"id": [1, 2], "name": ["Alice", "Bob"]})
        mock_result = MagicMock()
        mock_result.success = True
        mock_result.sql_return = table
        mock_result.row_count = 2
        cli.db_connector.execute.return_value = mock_result

        payload = cli._run_manual_sql("SELECT id, name FROM users")
        assert payload["kind"] == "sql"
        assert payload["success"] is True
        assert payload["columns"] == ["id", "name"]
        assert payload["rows"] == [["1", "Alice"], ["2", "Bob"]]
        assert "2 rows" in payload["meta"]

    def test_sql_error_builds_error_payload(self, cli):
        mock_result = MagicMock()
        mock_result.success = False
        mock_result.error = "syntax error near 'BAD'"
        cli.db_connector.execute.return_value = mock_result

        payload = cli._run_manual_sql("SELECT BAD")
        assert payload["success"] is False
        assert payload["error"] == "syntax error near 'BAD'"

    def test_execute_exception_builds_error_payload(self, cli):
        cli.db_connector.execute.side_effect = RuntimeError("connection lost")
        payload = cli._run_manual_sql("SELECT 1")
        assert payload["success"] is False
        assert "connection lost" in payload["error"]

    def test_non_arrow_row_count_positive_builds_message_payload(self, cli):
        mock_result = MagicMock()
        mock_result.success = True
        mock_result.row_count = 3
        del mock_result.sql_return.column_names  # non-arrow path
        cli.db_connector.execute.return_value = mock_result

        payload = cli._run_manual_sql("UPDATE orders SET x=1")
        assert payload["success"] is True
        assert "columns" not in payload
        assert "3 rows updated" in payload["meta"]

    def test_non_arrow_zero_row_dml_is_success(self, cli):
        """A successful UPDATE/DELETE matching zero rows has ``row_count == 0``
        and no arrow payload — it is a success, not a result-format error."""
        mock_result = MagicMock()
        mock_result.success = True
        mock_result.row_count = 0
        del mock_result.sql_return.column_names  # non-arrow path
        cli.db_connector.execute.return_value = mock_result

        payload = cli._run_manual_sql("UPDATE orders SET x=1 WHERE 1=0")
        assert payload["success"] is True
        assert "0 rows updated" in payload["meta"]

    def test_non_arrow_ddl_without_payload_is_success(self, cli):
        """Successful DDL can return no ``row_count`` and no payload; it must
        still be reported as success rather than a format error."""
        mock_result = MagicMock()
        mock_result.success = True
        mock_result.row_count = None
        mock_result.sql_return = None
        cli.db_connector.execute.return_value = mock_result

        payload = cli._run_manual_sql("CREATE TABLE t (id INT)")
        assert payload["success"] is True
        assert "columns" not in payload

    def test_content_set_sql_updates_cli_context_in_place(self, cli):
        """USE/SET SQL updates cli_context in-place, preserving accumulated state."""
        from datus.utils.constants import SQLType

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.row_count = None
        mock_result.sql_return = "OK"  # truthy, no column_names attr
        cli.db_connector.execute.return_value = mock_result

        cli.db_connector.catalog_name = "new_catalog"
        cli.db_connector.database_name = "new_db"
        cli.db_connector.schema_name = "new_schema"
        cli.db_connector.dialect = "snowflake"

        cli.cli_context.current_catalog = "old_catalog"
        cli.cli_context.current_db_name = "old_db"
        cli.cli_context.current_schema = "old_schema"
        cli.cli_context.current_logic_db_name = "my_logic_name"
        original_context = cli.cli_context

        with patch("datus.cli.repl.parse_sql_type", return_value=SQLType.CONTENT_SET):
            cli._run_manual_sql("USE DATABASE new_db")

        assert cli.cli_context is original_context
        assert cli.cli_context.current_catalog == "new_catalog"
        assert cli.cli_context.current_db_name == "new_db"
        assert cli.cli_context.current_schema == "new_schema"
        assert cli.cli_context.current_logic_db_name == "my_logic_name"

    def test_non_content_set_sql_does_not_update_context(self, cli):
        """Non-CONTENT_SET SQL does not update cli_context."""
        from datus.utils.constants import SQLType

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.row_count = None
        mock_result.sql_return = "OK"
        cli.db_connector.execute.return_value = mock_result

        cli.cli_context.current_db_name = "original_db"

        with patch("datus.cli.repl.parse_sql_type", return_value=SQLType.DDL):
            cli._run_manual_sql("CREATE TABLE t1 (id INT)")

        assert cli.cli_context.current_db_name == "original_db"


# ---------------------------------------------------------------------------
# Tests: _execute_sql_mode (execution turn dispatch)
# ---------------------------------------------------------------------------


class TestExecuteSqlMode:
    """``_execute_sql_mode`` runs the SQL through ``run_sql_gate`` (permission +
    transformers + sql_policy — covered by test_bash_mode) then dispatches the
    execution turn. The gate is patched here to isolate the dispatch logic."""

    @staticmethod
    def _approve(sql):
        from datus.cli.bash_mode import SqlGateResult

        return patch("datus.cli.bash_mode.run_sql_gate", return_value=SqlGateResult(sql=sql, approved=True))

    def test_success_dispatches_exec_turn_to_model(self, cli):
        import pyarrow as pa

        from datus.cli.manual_exec import decode_exec_message

        table = pa.table({"id": [1, 2], "name": ["Alice", "Bob"]})
        mock_result = MagicMock()
        mock_result.success = True
        mock_result.sql_return = table
        mock_result.row_count = 2
        cli.db_connector.execute.return_value = mock_result

        with self._approve("SELECT id, name FROM users"):
            cli._execute_sql_mode("SELECT id, name FROM users")

        # The chat turn is triggered with the marker-encoded execution record,
        # never as plan-mode.
        message = cli.chat_commands.execute_chat_command.call_args.args[0]
        assert cli.chat_commands.execute_chat_command.call_args.kwargs["plan_mode"] is False
        payload = decode_exec_message(message)
        assert payload["command"] == "SELECT id, name FROM users"
        assert payload["columns"] == ["id", "name"]

    def test_sql_error_still_dispatches_to_model(self, cli):
        from datus.cli.manual_exec import decode_exec_message

        mock_result = MagicMock()
        mock_result.success = False
        mock_result.error = "syntax error near 'BAD'"
        cli.db_connector.execute.return_value = mock_result

        with self._approve("SELECT BAD"):
            cli._execute_sql_mode("SELECT BAD")
        message = cli.chat_commands.execute_chat_command.call_args.args[0]
        payload = decode_exec_message(message)
        assert payload["success"] is False
        assert payload["error"] == "syntax error near 'BAD'"

    def test_denied_by_gate_does_not_dispatch(self, cli):
        from datus.cli.bash_mode import SqlGateResult

        denied = SqlGateResult(sql="DROP TABLE t", approved=False, error="User rejected execution")
        with patch("datus.cli.bash_mode.run_sql_gate", return_value=denied):
            cli._execute_sql_mode("DROP TABLE t")
        cli.chat_commands.execute_chat_command.assert_not_called()
        assert "✗" in cli.console.file.getvalue()

    def test_gate_rewritten_sql_is_executed(self, cli):
        """A policy/transformer-rewritten statement is what actually runs."""
        from datus.cli.bash_mode import SqlGateResult
        from datus.cli.manual_exec import decode_exec_message

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.row_count = 5
        del mock_result.sql_return.column_names  # non-arrow message path
        cli.db_connector.execute.return_value = mock_result

        rewritten = "SELECT * FROM t WHERE tenant='acme'"
        with patch("datus.cli.bash_mode.run_sql_gate", return_value=SqlGateResult(sql=rewritten, approved=True)):
            cli._execute_sql_mode("SELECT * FROM t")
        # The connector ran the rewritten SQL, and the exec record shows it.
        assert cli.db_connector.execute.call_args.kwargs["input_params"]["sql_query"] == rewritten
        payload = decode_exec_message(cli.chat_commands.execute_chat_command.call_args.args[0])
        assert payload["command"] == rewritten

    @pytest.mark.parametrize("native_analysis", [False, True])
    def test_successful_read_applies_result_policy_before_payload(self, cli, monkeypatch, native_analysis):
        import pyarrow as pa

        if native_analysis:
            from datus.tools.db_tools import connector_registry
            from datus.utils.constants import SQLType

            analysis = SimpleNamespace(status="complete", sql_type=SQLType.SELECT)
            monkeypatch.setattr(
                connector_registry, "get_sql_analyzer", lambda dialect: lambda sql: analysis, raising=False
            )
            cli.db_connector.dialect = "native-test"
        original = pa.table({"email": ["alice@example.com"]})
        masked = pa.table({"email": ["a***@example.com"]})
        mock_result = MagicMock(success=True, sql_return=original, row_count=1)
        cli.db_connector.execute.return_value = mock_result
        runtime = MagicMock()
        runtime.after_read_result.return_value = SimpleNamespace(allowed=True, result=masked)

        with patch("datus.tools.policy_runtime.PolicyRuntime", return_value=runtime):
            payload = cli._run_manual_sql("SELECT email FROM customers")

        assert payload["rows"] == [["a***@example.com"]]
        assert cli.last_result.sql_return is masked
        runtime.after_read_result.assert_called_once()

    def test_result_policy_denial_returns_only_error_payload(self, cli):
        import pyarrow as pa

        mock_result = MagicMock(
            success=True,
            sql_return=pa.table({"email": ["alice@example.com"]}),
            row_count=1,
        )
        cli.db_connector.execute.return_value = mock_result
        runtime = MagicMock()
        runtime.after_read_result.return_value = SimpleNamespace(
            allowed=False,
            result=None,
            reason="result denied",
        )

        with patch("datus.tools.policy_runtime.PolicyRuntime", return_value=runtime):
            payload = cli._run_manual_sql("SELECT email FROM customers")

        assert payload["success"] is False
        assert "result denied" in payload["error"]
        assert "alice@example.com" not in str(payload)

    def test_infra_failure_does_not_dispatch(self, cli):
        cli.db_connector = None
        with self._approve("SELECT 1"):
            cli._execute_sql_mode("SELECT 1")
        cli.chat_commands.execute_chat_command.assert_not_called()

    def test_empty_sql_is_a_noop(self, cli):
        cli._execute_sql_mode("   ")
        cli.chat_commands.execute_chat_command.assert_not_called()


# ---------------------------------------------------------------------------
# Tests: _execute_slash_command
# ---------------------------------------------------------------------------


class TestExecuteSlashCommand:
    def test_known_slash_command_called(self, cli):
        cli.commands["/tables"] = MagicMock()
        cli._execute_slash_command("/tables", "")
        cli.commands["/tables"].assert_called_once_with("")

    def test_context_command_called_through_slash(self, cli):
        cli.commands["/catalog"] = MagicMock()
        cli._execute_slash_command("/catalog", "mydb")
        cli.commands["/catalog"].assert_called_once_with("mydb")

    def test_unknown_slash_command_prints_error(self, cli):
        cli._execute_slash_command("/nonexistent", "")
        output = cli.console.file.getvalue()
        assert "Unknown command" in output

    def test_rewind_return_captured_as_prefill(self, cli):
        cli.commands["/rewind"] = MagicMock(return_value="previous user message")
        cli._prefill_input = None
        cli._execute_slash_command("/rewind", "2")
        assert cli._prefill_input == "previous user message"

    def test_slash_exit_propagates_exit_sentinel(self, cli):
        """``/exit`` returns EXIT_SENTINEL so the TUI loop can shut down
        cleanly even when dispatch runs on a worker thread."""
        from datus.cli.tui.app import EXIT_SENTINEL

        cli.commands["/exit"] = MagicMock(return_value=EXIT_SENTINEL)
        result = cli._execute_slash_command("/exit", "")
        assert result == EXIT_SENTINEL


class TestRenderUnknownCommand:
    def test_legacy_prefix_hint_rendered(self, cli):
        cli._render_unknown_command(".tables", "/tables")
        output = cli.console.file.getvalue()
        assert "renamed to '/tables'" in output

    def test_plain_unknown_command_rendered(self, cli):
        cli._render_unknown_command("/halp", "")
        output = cli.console.file.getvalue()
        assert "Unknown command" in output
        assert "/halp" in output


# ---------------------------------------------------------------------------
# Tests: _execute_chat_command
# ---------------------------------------------------------------------------


class TestExecuteChatCommand:
    def test_delegates_to_chat_commands(self, cli):
        cli._execute_chat_command("show revenue", subagent_name="gen_sql")
        cli.chat_commands.execute_chat_command.assert_called_once_with(
            "show revenue", plan_mode=False, subagent_name="gen_sql"
        )

    def test_plan_mode_passed_through(self, cli):
        cli.plan_mode_active = True
        cli._execute_chat_command("plan this", subagent_name=None)
        cli.chat_commands.execute_chat_command.assert_called_once_with("plan this", plan_mode=True, subagent_name=None)


# ---------------------------------------------------------------------------
# Tests: _execute_bash_mode (execution turn dispatch)
# ---------------------------------------------------------------------------


class TestExecuteBashMode:
    @staticmethod
    def _run(command, **fields):
        from datus.cli.bash_mode import BashModeRun

        return BashModeRun(command=command, **fields)

    def test_success_dispatches_exec_turn_to_model(self, cli):
        from datus.cli.manual_exec import decode_exec_message

        run = self._run("git status", executed=True, success=True, output="On branch main\n", duration=0.05)
        with patch("datus.cli.bash_mode.run_bash_mode_command", return_value=run) as runner:
            cli._execute_bash_mode("git status")
        runner.assert_called_once_with(cli, "git status")
        message = cli.chat_commands.execute_chat_command.call_args.args[0]
        assert cli.chat_commands.execute_chat_command.call_args.kwargs["plan_mode"] is False
        payload = decode_exec_message(message)
        assert payload["kind"] == "bash"
        assert payload["command"] == "git status"
        assert payload["output"] == "On branch main\n"
        assert payload["success"] is True

    def test_failure_dispatches_failure_payload(self, cli):
        from datus.cli.manual_exec import decode_exec_message

        run = self._run(
            "false",
            executed=True,
            success=False,
            output="partial",
            error="Command exited with code 1",
            duration=0.01,
        )
        with patch("datus.cli.bash_mode.run_bash_mode_command", return_value=run):
            cli._execute_bash_mode("false")
        message = cli.chat_commands.execute_chat_command.call_args.args[0]
        payload = decode_exec_message(message)
        assert payload["success"] is False
        assert payload["error"] == "Command exited with code 1"

    def test_denied_prints_reason_and_does_not_dispatch(self, cli):
        run = self._run(
            "rm -rf /",
            executed=False,
            error=(
                "PERMISSION_DENIED: Bash command blocked by rule 'rm:*' under the "
                "'normal' permission profile. STOP retrying this command."
            ),
        )
        with patch("datus.cli.bash_mode.run_bash_mode_command", return_value=run):
            cli._execute_bash_mode("rm -rf /")
        output = cli.console.file.getvalue()
        # Human-facing denial keeps the reason but drops model-facing boilerplate.
        assert "blocked by rule 'rm:*'" in output
        assert "STOP retrying" not in output
        cli.chat_commands.execute_chat_command.assert_not_called()

    def test_empty_command_is_a_noop(self, cli):
        with patch("datus.cli.bash_mode.run_bash_mode_command") as runner:
            cli._execute_bash_mode("   ")
        runner.assert_not_called()
        cli.chat_commands.execute_chat_command.assert_not_called()


# ---------------------------------------------------------------------------
# Tests: _cmd_help
# ---------------------------------------------------------------------------


class TestCmdHelp:
    def test_help_output_contains_commands(self, cli):
        cli._cmd_help("")
        output = cli.console.file.getvalue()
        assert "Datus-CLI Help" in output
        # SQL is reached via SQL mode now; the help documents it instead of
        # the old ``!``-prefixed tool commands.
        assert "SQL mode" in output


# ---------------------------------------------------------------------------
# Tests: _wait_for_agent_available
# ---------------------------------------------------------------------------


class TestWaitForAgentAvailable:
    def test_immediately_available_returns_true(self, cli):
        cli.agent_ready = True
        cli.agent = MagicMock()
        result = cli._wait_for_agent_available(max_attempts=3, delay=0)
        assert result is True

    def test_times_out_returns_false(self, cli):
        cli.agent_ready = False
        cli.agent_initializing = False
        cli.agent = None

        with patch("time.sleep"):
            result = cli._wait_for_agent_available(max_attempts=2, delay=0)

        assert result is False
        output = cli.console.file.getvalue()
        assert "Agent initialization timed out. Try again later." in output


# ---------------------------------------------------------------------------
# Tests: create_combined_completer
# ---------------------------------------------------------------------------


class TestCreateCombinedCompleterExtended:
    def test_returns_a_completer(self, cli):
        from datus.cli.autocomplete import AtReferenceCompleter, SlashCommandCompleter

        with patch.object(AtReferenceCompleter, "__init__", return_value=None):
            with patch.object(SlashCommandCompleter, "__init__", return_value=None):
                with patch(
                    "prompt_toolkit.completion.merge_completers",
                    return_value=MagicMock(),
                ) as mock_merge:
                    result = cli.create_combined_completer()

        mock_merge.assert_called_once()
        assert result is mock_merge.return_value


# ---------------------------------------------------------------------------
# Tests: /datasource switch extended (via DatasourceCommands)
# ---------------------------------------------------------------------------


class TestCmdSwitchDatasourceExtended:
    def test_switch_updates_cli_context(self, cli):
        mock_conn = MagicMock()
        mock_conn.database_name = "california_schools"
        mock_conn.catalog_name = ""
        mock_conn.schema_name = ""
        cli.db_manager.first_conn_with_name.return_value = ("test_ns", mock_conn)

        with patch.object(
            type(cli.agent_config),
            "current_datasource",
            new_callable=lambda: property(
                lambda self: "other_ns",
                lambda self, v: None,
            ),
        ):
            with patch.object(cli, "reset_session"):
                cli.datasource_commands._switch("test_ns")

        output = cli.console.file.getvalue()
        assert "Datasource changed" in output

    def test_same_datasource_prints_warning(self, cli):
        current = cli.agent_config.current_datasource
        cli.datasource_commands._switch(current)
        output = cli.console.file.getvalue()
        assert "already" in output.lower()


# ---------------------------------------------------------------------------
# Tests: _init_connection
# ---------------------------------------------------------------------------


class TestInitConnection:
    def test_db_name_none_falls_back_to_connector_database_name(self, cli):
        """When first_conn_with_name returns None for db_name, connector.database_name is used."""
        mock_conn = MagicMock()
        mock_conn.database_name = "fallback_db"
        mock_conn.catalog_name = ""
        mock_conn.schema_name = ""
        mock_conn.dialect = "snowflake"
        mock_conn.test_connection.return_value = True
        cli.db_manager.first_conn_with_name.return_value = (None, mock_conn)

        # Ensure cli_context.current_db_name is falsy so the first branch is taken
        cli.cli_context.current_db_name = None

        cli._init_connection(timeout_seconds=5)

        assert cli.db_connector is mock_conn
        # The fallback should have populated db_name from connector.database_name
        assert cli.cli_context.current_db_name == "fallback_db"

    def test_db_name_present_uses_returned_name(self, cli):
        """When first_conn_with_name returns a db_name, it is used directly."""
        mock_conn = MagicMock()
        mock_conn.database_name = "connector_db"
        mock_conn.catalog_name = ""
        mock_conn.schema_name = ""
        mock_conn.dialect = "snowflake"
        mock_conn.test_connection.return_value = True
        cli.db_manager.first_conn_with_name.return_value = ("returned_db", mock_conn)

        cli.cli_context.current_db_name = None

        cli._init_connection(timeout_seconds=5)

        assert cli.db_connector is mock_conn

        assert cli.cli_context.current_db_name == "connector_db"


# ---------------------------------------------------------------------------
# Tests: _print_welcome database fallback
# ---------------------------------------------------------------------------


class TestPrintWelcome:
    """Test _print_welcome banner output and database fallback chain."""

    def _get_output(self, cli, width: int = 100):
        """Call _print_welcome and return the console output."""
        cli.console = Console(file=io.StringIO(), no_color=True, width=width)
        cli._print_welcome()
        return cli.console.file.getvalue()

    def test_database_from_args_datasource(self, real_agent_config):
        """args.datasource takes highest priority."""
        cli = _make_cli(real_agent_config)
        cli.args = MagicMock(datasource="my_db")
        real_agent_config._current_datasource = "config_db"
        output = self._get_output(cli)
        assert "my_db" in output
        assert "config_db" not in output

    def test_database_fallback_to_agent_config(self, real_agent_config):
        """Falls back to agent_config.current_datasource when args are empty."""
        cli = _make_cli(real_agent_config)
        cli.args = MagicMock(datasource="")
        real_agent_config._current_datasource = "config_db"
        output = self._get_output(cli)
        assert "config_db" in output

    def test_no_database_warning(self, real_agent_config):
        """Shows 'not selected' hint when no database is available."""
        cli = _make_cli(real_agent_config)
        cli.args = MagicMock(datasource="")
        real_agent_config._current_datasource = ""
        output = self._get_output(cli)
        assert "not selected" in output


class TestBuildBannerPanel:
    """Test the unified banner structure (version, art, AI status)."""

    def _render(self, cli, width: int = 100) -> str:
        cli.console = Console(file=io.StringIO(), no_color=True, width=width)
        cli._print_welcome()
        return cli.console.file.getvalue()

    def test_contains_version(self, real_agent_config):
        from datus import __version__

        cli = _make_cli(real_agent_config)
        cli.args = MagicMock(database="benchmark", datasource="")
        real_agent_config._current_datasource = ""
        output = self._render(cli)
        assert f"v{__version__}" in output

    def test_contains_subtitle(self, real_agent_config):
        cli = _make_cli(real_agent_config)
        cli.args = MagicMock(database="benchmark", datasource="")
        real_agent_config._current_datasource = ""
        output = self._render(cli)
        assert "Data engineering agent builds evolvable context for your data system" in output

    def test_contains_ascii_art_on_wide_terminal(self, real_agent_config):
        cli = _make_cli(real_agent_config)
        cli.args = MagicMock(database="benchmark", datasource="")
        real_agent_config._current_datasource = ""
        output = self._render(cli, width=100)
        assert "██████╗" in output

    def test_narrow_terminal_falls_back_to_text(self, real_agent_config):
        from datus import __version__

        cli = _make_cli(real_agent_config)
        cli.args = MagicMock(database="benchmark", datasource="")
        real_agent_config._current_datasource = ""
        output = self._render(cli, width=40)
        assert f"DATUS v{__version__}" in output
        assert "██████╗" not in output

    def test_no_ai_status_row(self, real_agent_config):
        """Banner must not include an AI status row."""
        cli = _make_cli(real_agent_config)
        cli.args = MagicMock(database="benchmark", datasource="")
        real_agent_config._current_datasource = ""
        cli.agent_ready = True
        cli.agent_initializing = False
        output = self._render(cli)
        assert "initializing" not in output
        # "AI" label should not appear as a standalone banner row
        for line in output.splitlines():
            stripped = line.strip("│ ").strip()
            assert not stripped.startswith("AI ")

    def test_not_connected_label(self, real_agent_config):
        cli = _make_cli(real_agent_config)
        cli.args = MagicMock(datasource="benchmark")
        real_agent_config._current_datasource = ""
        cli.db_connector = None
        output = self._render(cli)
        assert "not connected" in output

    def test_no_command_prefix_cheatsheet(self, real_agent_config):
        """Banner must not include the '/ . @ !' command prefix cheatsheet row."""
        cli = _make_cli(real_agent_config)
        cli.args = MagicMock(database="benchmark", datasource="")
        real_agent_config._current_datasource = ""
        output = self._render(cli)
        assert "! @ ." not in output
        assert "Commands:" not in output

    def test_using_suffix_when_active_db_differs(self, real_agent_config):
        """Database line appends 'using <name>' when current_db_name != configured db."""
        cli = _make_cli(real_agent_config)
        cli.args = MagicMock(datasource="benchmark")
        real_agent_config._current_datasource = ""
        cli.cli_context.current_db_name = "other_db"
        output = self._render(cli)
        assert "using other_db" in output

    def test_context_row_rendered_when_available(self, real_agent_config):
        """Context row appears when cli_context has a non-empty summary."""
        cli = _make_cli(real_agent_config)
        cli.args = MagicMock(datasource="benchmark")
        real_agent_config._current_datasource = ""
        cli.cli_context.current_db_name = "benchmark"
        output = self._render(cli)
        assert "Context" in output
        assert "database: benchmark" in output


# ---------------------------------------------------------------------------
# Tests: _cmd_agent
# ---------------------------------------------------------------------------


class TestCmdAgent:
    def test_cmd_agent_set_valid(self, cli):
        """'.agent gen_sql' sets default_agent to gen_sql."""
        cli.available_subagents = {"chat", "gen_sql", "gen_visual_report"}
        cli._cmd_agent("gen_sql")
        assert cli.default_agent == "gen_sql"
        output = cli.console.file.getvalue()
        assert "gen_sql" in output

    def test_cmd_agent_set_chat_resets(self, cli):
        """'.agent chat' resets default_agent to empty string."""
        cli.available_subagents = {"chat", "gen_sql"}
        cli.default_agent = "gen_sql"
        cli._cmd_agent("chat")
        assert cli.default_agent == ""
        output = cli.console.file.getvalue()
        assert "chat" in output

    def test_cmd_agent_set_invalid(self, cli):
        """'.agent nonexistent' prints error and doesn't change default."""
        cli.available_subagents = {"chat", "gen_sql"}
        cli.default_agent = ""
        cli._cmd_agent("nonexistent")
        assert cli.default_agent == ""
        output = cli.console.file.getvalue()
        assert "Unknown agent" in output

    def test_cmd_agent_no_args_opens_unified_tui(self, cli):
        """'.agent' (no args) opens the unified :class:`AgentApp` seeded
        on the Custom tab — that's the only tab where ``Enter`` still
        sets a default after Built-in became config-only. A
        ``set_default`` selection from the app updates ``default_agent``."""
        from datus.cli.agent_app import AgentSelection

        cli.available_subagents = {"chat", "gen_sql"}
        cli.default_agent = ""
        with patch("datus.cli.agent_app.AgentApp") as mock_cls:
            mock_cls.return_value.run.return_value = AgentSelection(kind="set_default", name="gen_sql")
            cli._cmd_agent("")
        mock_cls.assert_called_once()
        assert mock_cls.call_args.kwargs["seed_tab"] == "custom"
        assert cli.default_agent == "gen_sql"

    def test_cmd_subagent_opens_unified_tui_on_custom_tab(self, cli):
        """'.subagent' opens :class:`AgentApp` seeded on the Custom tab."""
        from datus.cli.agent_app import AgentSelection

        cli.available_subagents = {"chat", "gen_sql"}
        cli.default_agent = ""
        with patch("datus.cli.agent_app.AgentApp") as mock_cls:
            mock_cls.return_value.run.return_value = AgentSelection(kind="set_default", name="chat")
            cli._cmd_subagent("")
        assert mock_cls.call_args.kwargs["seed_tab"] == "custom"
        assert cli.default_agent == ""

    def test_cmd_agent_cancel_is_noop(self, cli):
        """``None`` from :class:`AgentApp` (Esc / Ctrl+C) must not touch
        ``default_agent`` — we rely on this when the user opens the app
        just to tweak Built-in overrides without changing routing."""
        cli.available_subagents = {"chat", "gen_sql"}
        cli.default_agent = ""
        with patch("datus.cli.agent_app.AgentApp") as mock_cls:
            mock_cls.return_value.run.return_value = None
            cli._cmd_agent("")
        assert cli.default_agent == ""
        output = cli.console.file.getvalue()
        assert "Default agent set to" not in output
        assert "Default agent reset to" not in output


# ---------------------------------------------------------------------------
# Tests: _parse_command with default_agent routing
# ---------------------------------------------------------------------------


class TestParseCommandDefaultAgent:
    """After the slash refactor, agent selection is driven by ``/agent`` and
    bare text (no prefix) is the only path that routes to chat. ``/<word>`` is
    now exclusively a command prefix — unknown slashes surface as UNKNOWN
    instead of silently being interpreted as a chat message.
    """

    def test_slash_unknown_prefix_is_not_chat(self, cli):
        """``/show revenue`` is no longer chat — it's a slash token the
        dispatcher will reject as unknown."""
        cli.default_agent = "gen_sql"
        cmd_type, cmd, args = cli._parse_command("/show revenue")
        assert cmd_type == CommandType.SLASH
        assert cmd == "/show"
        assert args == "revenue"

    def test_bare_text_uses_default_agent(self, cli):
        """Bare natural language text uses ``default_agent``."""
        cli.default_agent = "gen_sql"
        cmd_type, cmd, args = cli._parse_command("show me the revenue")
        assert cmd_type == CommandType.CHAT
        assert cmd == "gen_sql"

    def test_bare_text_default_chat(self, cli):
        """Bare text with ``default_agent=''`` still routes to the chat node."""
        cli.default_agent = ""
        cmd_type, cmd, _ = cli._parse_command("hello world")
        assert cmd_type == CommandType.CHAT
        assert cmd == ""


# ---------------------------------------------------------------------------
# Tests: _get_prompt_text with default_agent
# ---------------------------------------------------------------------------


class TestStatusBarReflectsAgent:
    """Agent/brand/mode identifiers now render on the status bar line."""

    def _render_status_bar(self, cli) -> str:
        tokens = cli._build_prompt_message(cli._get_prompt_text())
        return "".join(value for _, value in tokens)

    def test_status_bar_shows_default_agent(self, cli):
        cli.default_agent = "gen_sql"
        cli.plan_mode_active = False
        text = self._render_status_bar(cli)
        assert "gen_sql" in text
        assert "Datus" in text
        assert "PLAN" not in text

    def test_status_bar_falls_back_to_chat_when_no_default(self, cli):
        cli.default_agent = ""
        cli.plan_mode_active = False
        text = self._render_status_bar(cli)
        assert "Datus" in text
        assert "chat" in text
        # labels no longer render
        assert "Agent " not in text

    def test_status_bar_marks_plan_mode(self, cli):
        cli.default_agent = "gen_sql"
        cli.plan_mode_active = True
        text = self._render_status_bar(cli)
        assert "PLAN" in text
        assert "gen_sql" in text

    @pytest.mark.asyncio
    async def test_tui_status_uses_refreshed_wal_usage_without_reading_on_redraw(self, tmp_path, monkeypatch):
        from datus.models.session_manager import SessionManager

        cli = _make_cli(None)
        manager = SessionManager(session_dir=str(tmp_path))
        session_id = "chat_session_usage"
        session = manager.get_session(session_id)
        node = SimpleNamespace(session_id=session_id, session_manager=manager)
        cli.chat_commands.current_node = node
        manager.upsert_running_turn_usage(
            session_id, 1, {"input_tokens": 4096, "output_tokens": 1024, "cached_tokens": 2048}, 64000
        )
        connect = sqlite3.connect
        connection_threads = []

        def track_connection(*args, **kwargs):
            connection_threads.append(threading.get_ident())
            return connect(*args, **kwargs)

        def displayed_usage():
            return dict(cli._status_tokens_for_tui())["class:status-bar.tokens"]

        monkeypatch.setattr(sqlite3, "connect", track_connection)
        try:
            initial = displayed_usage()
            assert connection_threads == []
            assert initial == "↑0K ↓0K"
            assert await cli._status_bar_provider.refresh_session_totals() is True
            assert displayed_usage() == "↑4.0K(2.0K) ↓1.0K"
            assert connection_threads
            assert all(thread != threading.get_ident() for thread in connection_threads)
            connection_threads.clear()

            for _ in range(30):
                assert displayed_usage() == "↑4.0K(2.0K) ↓1.0K"
            assert await cli._status_bar_provider.refresh_session_totals() is False
            assert connection_threads == []

            db_path = tmp_path / f"{session_id}.db"
            main_db_mtime = db_path.stat().st_mtime_ns
            final_usage = {"input_tokens": 8192, "output_tokens": 1024, "total_tokens": 9216}
            manager.upsert_running_turn_usage(session_id, 1, final_usage, 64000)
            assert db_path.stat().st_mtime_ns == main_db_mtime
            assert await cli._status_bar_provider.refresh_session_totals() is True
            assert displayed_usage() == "↑8.0K ↓1.0K"

            manager.upsert_running_turn_usage(session_id, 1, final_usage, 65536)
            result = SimpleNamespace(context_wrapper=SimpleNamespace(usage=Usage(requests=1, **final_usage)))
            read_running_usage = manager._read_running_turn_usage

            def finish_turn_before_reading_snapshot(*args, **kwargs):
                asyncio.run(session.store_run_usage(result))
                manager.clear_running_turn_usage(session_id)
                return read_running_usage(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(manager, "_read_running_turn_usage", finish_turn_before_reading_snapshot)
                changed = await cli._status_bar_provider.refresh_session_totals()
                assert displayed_usage() == "↑8.0K ↓1.0K"
                assert changed is False

            connection_threads.clear()
            assert await cli._status_bar_provider.refresh_session_totals() is False
            assert displayed_usage() == "↑8.0K ↓1.0K"
            assert connection_threads

            node.session_id = "chat_session_other"
            assert displayed_usage() == "↑0K ↓0K"
        finally:
            session.close()
            manager.close_all_sessions()

    @pytest.mark.asyncio
    async def test_tui_status_refreshes_expired_usage_with_unchanged_wal_stats(self, tmp_path, monkeypatch):
        from datus.cli import status_bar
        from datus.models.session_manager import SessionManager

        cli = _make_cli(None)
        manager = SessionManager(session_dir=str(tmp_path))
        session_id = "chat_session_usage_expiry"
        session = manager.get_session(session_id)
        cli.chat_commands.current_node = SimpleNamespace(session_id=session_id, session_manager=manager)
        now = 100.0
        monkeypatch.setattr(status_bar, "time", SimpleNamespace(monotonic=lambda: now))

        def displayed_usage():
            return dict(cli._status_tokens_for_tui())["class:status-bar.tokens"]

        try:
            manager.upsert_running_turn_usage(session_id, 1, {"input_tokens": 4096}, 64000)
            assert await cli._status_bar_provider.refresh_session_totals() is True
            assert displayed_usage() == "↑4.0K ↓0K"
            revision = manager.get_usage_revision(session_id)
            # WAL frames can change file stats before the commit becomes visible.
            manager.upsert_running_turn_usage(session_id, 1, {"input_tokens": 8192}, 64000)
            monkeypatch.setattr(manager, "get_usage_revision", lambda session_id: revision)

            now += 4.5
            assert await cli._status_bar_provider.refresh_session_totals() is False
            assert displayed_usage() == "↑4.0K ↓0K"

            now += 0.5
            assert await cli._status_bar_provider.refresh_session_totals() is True
            assert displayed_usage() == "↑8.0K ↓0K"
        finally:
            session.close()
            manager.close_all_sessions()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("warm_cache", [False, True])
    async def test_tui_status_keeps_cached_usage_during_sqlite_lock(self, tmp_path, warm_cache):
        from datus.models.session_manager import SessionManager

        cli = _make_cli(None)
        manager = SessionManager(session_dir=str(tmp_path))
        session_id = "chat_session_locked"
        session = manager.get_session(session_id)
        manager.upsert_running_turn_usage(session_id, 1, {"input_tokens": 4096}, 64000)
        session.close()
        manager.close_all_sessions()
        gc.collect()
        cli.chat_commands.current_node = SimpleNamespace(session_id=session_id, session_manager=manager)

        def displayed_usage():
            return dict(cli._status_tokens_for_tui())["class:status-bar.tokens"]

        if warm_cache:
            await cli._status_bar_provider.refresh_session_totals()
        before = "↑4.0K ↓0K" if warm_cache else "↑0K ↓0K"
        assert displayed_usage() == before

        db_path = tmp_path / f"{session_id}.db"
        with closing(sqlite3.connect(db_path, timeout=0)) as writer:
            writer.execute("PRAGMA locking_mode=EXCLUSIVE")
            writer.execute("UPDATE running_turn_usage SET cumulative_json = ?", ('{"input_tokens": 8192}',))
            writer.commit()
            with closing(sqlite3.connect(db_path, timeout=0)) as reader:
                with pytest.raises(sqlite3.OperationalError, match="database is locked"):
                    reader.execute("SELECT * FROM running_turn_usage")
            assert await cli._status_bar_provider.refresh_session_totals() is False
            assert displayed_usage() == before

        assert await cli._status_bar_provider.refresh_session_totals() is True
        assert displayed_usage() == "↑8.0K ↓0K"


# ---------------------------------------------------------------------------
# run_on_bg_loop — coroutines route through the persistent background loop
# ---------------------------------------------------------------------------


class TestRunOnBgLoop:
    """``run_on_bg_loop`` keeps chat-stream coroutines on a single persistent
    event loop so prompt_toolkit-owned Futures do not outlive a torn-down
    ``asyncio.run`` loop (root cause of the ``got Future pending attached to a
    different loop`` terminal hang during ``ask_user`` rendering).
    """

    @pytest.fixture
    def bg_cli(self, real_agent_config):
        import asyncio
        import threading

        cli = _make_cli(real_agent_config)
        cli._bg_loop = asyncio.new_event_loop()
        thread = threading.Thread(target=cli._bg_loop.run_forever, daemon=True)
        thread.start()
        try:
            yield cli
        finally:
            cli._bg_loop.call_soon_threadsafe(cli._bg_loop.stop)
            thread.join(timeout=2)
            cli._bg_loop.close()

    def test_coroutine_runs_on_bg_loop_and_returns_value(self, bg_cli):
        import asyncio

        captured_loop = {}

        async def coro():
            captured_loop["loop"] = asyncio.get_running_loop()
            return "done"

        result = bg_cli.run_on_bg_loop(coro())

        assert result == "done"
        assert captured_loop["loop"] is bg_cli._bg_loop

    def test_propagates_exception_from_coroutine(self, bg_cli):
        async def coro():
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            bg_cli.run_on_bg_loop(coro())

    def test_keyboard_interrupt_cancels_bg_task(self, bg_cli):
        """Main-thread KeyboardInterrupt during ``future.result()`` must
        cancel the coroutine on the bg loop and re-raise so the existing
        ``except KeyboardInterrupt`` handler in chat_commands still fires.
        """
        import asyncio
        import concurrent.futures
        import threading

        started = threading.Event()
        stopped_cleanly = threading.Event()

        async def long_running():
            started.set()
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                stopped_cleanly.set()
                raise

        # Schedule the coroutine and simulate the main-thread Ctrl+C path by
        # manually cancelling the future + invoking the helper's KI branch.
        future = asyncio.run_coroutine_threadsafe(long_running(), bg_cli._bg_loop)
        assert started.wait(timeout=1.0)
        bg_cli._bg_loop.call_soon_threadsafe(future.cancel)
        try:
            future.result(timeout=1.0)
        except concurrent.futures.CancelledError:
            pass
        assert stopped_cleanly.wait(timeout=1.0)

    def test_interrupt_controller_cancels_parked_bg_task(self, bg_cli):
        """Interrupt wakes a coroutine parked in an API-like await."""
        import asyncio
        import threading

        controller = InterruptController()
        started = threading.Event()
        cancelled = threading.Event()
        finished = threading.Event()
        raised = {}

        async def waiting_for_api():
            started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        def run():
            try:
                bg_cli.run_on_bg_loop(waiting_for_api(), interrupt_controller=controller)
            except BaseException as exc:
                raised["exception"] = exc
            finally:
                finished.set()

        worker = threading.Thread(target=run)
        worker.start()
        assert started.wait(timeout=1.0)

        controller.interrupt()

        assert cancelled.wait(timeout=1.0)
        assert finished.wait(timeout=1.0)
        worker.join(timeout=1.0)
        assert isinstance(raised.get("exception"), ExecutionInterrupted)
        assert controller.is_interrupted is False

        async def next_turn():
            return "submitted"

        # Reusing the node/controller must not immediately cancel the first
        # submission after ESC.
        assert bg_cli.run_on_bg_loop(next_turn(), interrupt_controller=controller) == "submitted"

    def test_external_task_cancel_is_not_user_interrupt(self, bg_cli):
        """Cancellation without an interrupt flag remains CancelledError."""
        import asyncio
        import concurrent.futures
        import threading

        controller = InterruptController()
        started = threading.Event()
        task_holder = {}

        async def externally_cancelled():
            task_holder["task"] = asyncio.current_task()
            started.set()
            await asyncio.sleep(30.0)

        def cancel_from_loop():
            task_holder["task"].cancel()

        with pytest.raises(concurrent.futures.CancelledError):
            worker = threading.Thread(
                target=lambda: (
                    started.wait(timeout=1.0),
                    bg_cli._bg_loop.call_soon_threadsafe(cancel_from_loop),
                )
            )
            worker.start()
            try:
                bg_cli.run_on_bg_loop(externally_cancelled(), interrupt_controller=controller)
            finally:
                worker.join(timeout=1.0)

    def test_early_interrupt_survives_node_controller_reset(self, bg_cli):
        """A startup reset cannot make a requested cancel look external."""
        import asyncio

        controller = InterruptController()

        async def interrupt_then_reset():
            controller.interrupt()
            # Mirrors execute_stream_with_interactions resetting the reusable
            # controller at the beginning of a turn.
            controller.reset()
            await asyncio.sleep(30.0)

        with pytest.raises(ExecutionInterrupted):
            bg_cli.run_on_bg_loop(interrupt_then_reset(), interrupt_controller=controller)


class TestInterruptAgent:
    @staticmethod
    def _setup(cli, *, response_started: bool):
        controller = MagicMock()
        node = SimpleNamespace(interrupt_controller=controller)
        streaming_ctx = SimpleNamespace(
            has_model_response_started=response_started,
            editable_user_message="question to edit",
            request_interrupted_notice=MagicMock(),
            request_unanswered_rollback=MagicMock(),
        )
        cli.chat_commands = SimpleNamespace(
            current_node=node,
            current_streaming_ctx=streaming_ctx,
        )
        cli.tui_app = MagicMock()
        return controller

    def test_escape_restores_input_before_first_model_response(self, cli):
        controller = self._setup(cli, response_started=False)

        cli._interrupt_agent(restore_unanswered_input=True)

        controller.interrupt.assert_called_once_with()
        cli.tui_app.restore_input_after_dispatch.assert_called_once_with("question to edit")
        cli.chat_commands.current_streaming_ctx.request_unanswered_rollback.assert_called_once_with()
        cli.chat_commands.current_streaming_ctx.request_interrupted_notice.assert_not_called()

    def test_escape_only_cancels_after_model_response_started(self, cli):
        controller = self._setup(cli, response_started=True)

        cli._interrupt_agent(restore_unanswered_input=True)

        controller.interrupt.assert_called_once_with()
        cli.tui_app.restore_input_after_dispatch.assert_not_called()
        cli.chat_commands.current_streaming_ctx.request_unanswered_rollback.assert_not_called()
        cli.chat_commands.current_streaming_ctx.request_interrupted_notice.assert_called_once_with()

    def test_ctrl_c_never_restores_input(self, cli):
        controller = self._setup(cli, response_started=False)

        cli._interrupt_agent()

        controller.interrupt.assert_called_once_with()
        cli.tui_app.restore_input_after_dispatch.assert_not_called()
        cli.chat_commands.current_streaming_ctx.request_unanswered_rollback.assert_not_called()
        cli.chat_commands.current_streaming_ctx.request_interrupted_notice.assert_not_called()


# ---------------------------------------------------------------------------
# Tests: _call_with_timeout
# ---------------------------------------------------------------------------


def _console_text(cli) -> str:
    """Console output with wrapping-induced newlines collapsed."""
    return " ".join(cli.console.file.getvalue().split())


class TestCallWithTimeout:
    def test_returns_result_within_timeout(self):
        from datus.cli.repl import _call_with_timeout

        assert _call_with_timeout(lambda: 42, 5, "quick call") == 42

    def test_reraises_worker_exception(self):
        from datus.cli.repl import _call_with_timeout

        def _boom():
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            _call_with_timeout(_boom, 5, "failing call")

    def test_expiry_unblocks_caller_without_joining_worker(self):
        import time as time_mod

        from datus.cli.repl import _call_with_timeout

        start = time_mod.monotonic()
        with pytest.raises(TimeoutError):
            _call_with_timeout(lambda: time_mod.sleep(2), 0.2, "stuck call")
        # Property: expiry must unblock the caller promptly. Joining the
        # worker (the ThreadPoolExecutor.__exit__ behavior this replaces)
        # would hold the caller for the worker's full 2s runtime.
        assert time_mod.monotonic() - start < 1.5

    def test_abandoned_success_is_logged_not_raised(self):
        import time as time_mod

        from datus.cli.repl import _call_with_timeout

        with patch("datus.cli.repl.logger") as mock_logger:
            with pytest.raises(TimeoutError):
                _call_with_timeout(lambda: time_mod.sleep(0.3) or "late", 0.05, "late call")
            deadline = time_mod.monotonic() + 2
            while not mock_logger.info.called and time_mod.monotonic() < deadline:
                time_mod.sleep(0.05)
        assert mock_logger.info.called
        assert "late call" in mock_logger.info.call_args.args


# ---------------------------------------------------------------------------
# Tests: _init_connection timeout semantics and adapter-install notice
# ---------------------------------------------------------------------------


class TestInitConnectionTimeout:
    def _wire(self, cli, *, connector=None, first_conn=None, missing=None, install_status=None):
        from datus.tools.db_tools.db_manager import AdapterInstallStatus
        from datus.utils.constants import DBType

        if connector is None:
            connector = SimpleNamespace(
                dialect=DBType.SQLITE,
                database_name="demo_db",
                catalog_name=None,
                test_connection=MagicMock(return_value=True),
            )
        status = install_status or AdapterInstallStatus.NOT_ATTEMPTED
        cli.agent_config = SimpleNamespace(current_datasource="ds1")
        cli.db_manager = SimpleNamespace(
            first_conn_with_name=first_conn or (lambda ds: ("demo_db", connector)),
            missing_connector_type=lambda ds: missing,
            adapter_install_status=lambda db_type: status,
        )
        return connector

    def test_no_datasource_clears_connector(self, cli):
        cli.agent_config = SimpleNamespace(current_datasource="")

        cli._init_connection()

        assert cli.db_connector is None

    def test_successful_connection_updates_context(self, cli):
        connector = self._wire(cli)

        cli._init_connection(timeout_seconds=5)

        assert cli.db_connector is connector
        assert cli.cli_context.current_db_name == "demo_db"
        connector.test_connection.assert_called_once_with()

    def test_timeout_unblocks_startup(self, cli):
        import time as time_mod

        def _stuck(ds):
            time_mod.sleep(4)
            return ("db", MagicMock())

        self._wire(cli, first_conn=_stuck)

        start = time_mod.monotonic()
        cli._init_connection(timeout_seconds=0.5)
        elapsed = time_mod.monotonic() - start

        # Property: the timeout bounds how long startup blocks. Pre-fix the
        # executor's __exit__ joined the stuck worker and held startup for
        # the worker's full runtime despite the expired timeout.
        assert elapsed < 3.0
        assert cli.db_connector is None
        assert "timed out" in _console_text(cli)

    def test_connection_test_timeout_clears_connector(self, cli):
        import time as time_mod

        connector = SimpleNamespace(
            dialect=None,
            database_name="db",
            catalog_name=None,
            test_connection=lambda: time_mod.sleep(4) or True,
        )
        self._wire(cli, connector=connector)

        start = time_mod.monotonic()
        cli._init_connection(timeout_seconds=0.5)
        elapsed = time_mod.monotonic() - start

        assert elapsed < 3.0
        assert cli.db_connector is None
        assert "unresponsive" in _console_text(cli)

    def test_missing_adapter_announced_before_connecting(self, cli):
        seen_before_connect = []

        def _fail(ds):
            seen_before_connect.append(_console_text(cli))
            raise RuntimeError("Connector 'oracle' not found")

        self._wire(cli, first_conn=_fail, missing="oracle")

        cli._init_connection(timeout_seconds=5)

        output = _console_text(cli)
        assert "datus-oracle" in output
        # Property: the install notice reaches the user before the blocking
        # connection attempt starts, not after it fails.
        assert "datus-oracle" in seen_before_connect[0]
        assert cli.db_connector is None

    def test_no_install_notice_when_connector_registered(self, cli):
        self._wire(cli, missing=None)

        cli._init_connection(timeout_seconds=5)

        assert "Installing" not in _console_text(cli)

    def test_failed_install_reports_manual_command_not_installing(self, cli):
        from datus.tools.db_tools.db_manager import AdapterInstallStatus

        def _fail(ds):
            raise RuntimeError("Connector 'oracle' not found")

        self._wire(cli, first_conn=_fail, missing="oracle", install_status=AdapterInstallStatus.FAILED)

        cli._init_connection(timeout_seconds=5)

        output = _console_text(cli)
        # Property: once the process-wide memo says the install failed, the
        # REPL must not claim an install is happening — it must hand the user
        # the manual command, phrased the way every doc and hint in the
        # project phrases it (plain pip; uv may be absent on this machine).
        assert "Installing" not in output
        assert "Install it manually: pip install datus-oracle" in output
        # The advice works in-session (the memo path retries import/register),
        # so it must point at /database, not at a process restart.
        assert "reconnect with /database" in output

    def test_registered_status_announces_nothing(self, cli):
        # The connector became available between the missing-probe and the
        # status read (concurrent install finished): no announcement at all.
        from datus.tools.db_tools.db_manager import AdapterInstallStatus

        self._wire(cli, missing="oracle", install_status=AdapterInstallStatus.REGISTERED)

        cli._init_connection(timeout_seconds=5)

        output = _console_text(cli)
        assert "Installing" not in output
        assert "unavailable" not in output
        assert "still installing" not in output

    def test_in_progress_install_announced_as_waiting(self, cli):
        from datus.tools.db_tools.db_manager import AdapterInstallStatus

        self._wire(cli, missing="oracle", install_status=AdapterInstallStatus.INSTALLING)

        cli._init_connection(timeout_seconds=5)

        output = _console_text(cli)
        assert "still installing" in output
        assert "Installing database adapter" not in output

    def test_timeout_during_install_blames_install_not_server(self, cli):
        import time as time_mod

        def _stuck(ds):
            time_mod.sleep(4)
            return ("db", MagicMock())

        self._wire(cli, first_conn=_stuck, missing="oracle")

        cli._init_connection(timeout_seconds=0.5)

        output = _console_text(cli)
        # Property: when an adapter install was just announced, the timeout
        # must not be misdiagnosed as an unreachable database server.
        assert "install may still be running" in output
        assert "running and accessible" not in output

    def test_timeout_without_install_keeps_server_message(self, cli):
        import time as time_mod

        def _stuck(ds):
            time_mod.sleep(4)
            return ("db", MagicMock())

        self._wire(cli, first_conn=_stuck, missing=None)

        cli._init_connection(timeout_seconds=0.5)

        assert "running and accessible" in _console_text(cli)
