# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Deterministic acceptance coverage for user-facing core CLI entrypoints."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from rich.console import Console

from datus.cli.bootstrap_bi_commands import _DASHBOARD_BOOTSTRAP_PROMPT, BootstrapBiCommands
from datus.cli.bootstrap_streams import stream_semantic_modeling
from datus.cli.build_kb_commands import BuildKbCommands
from datus.cli.datasource_commands import DatasourceCommands
from datus.cli.init_commands import _INIT_PROMPT, InitCommands
from datus.cli.input_modes import InputMode
from datus.cli.model_commands import ModelCommands
from datus.cli.plugin_commands import PluginCommands
from datus.cli.repl import CommandType, DatusCLI
from datus.cli.skill_command_utils import render_skill_prompt
from datus.cli.slash_registry import lookup
from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus

pytestmark = pytest.mark.acceptance


def _console() -> Console:
    return Console(file=io.StringIO(), force_terminal=False, width=120, log_path=False)


def _action(
    message: str,
    *,
    action_type: str = "probe",
    status: ActionStatus = ActionStatus.SUCCESS,
) -> ActionHistory:
    return ActionHistory.create_action(
        role=ActionRole.TOOL,
        action_type=action_type,
        messages=message,
        input_data={"function_name": action_type},
        status=status,
    )


def _build_core_cli() -> DatusCLI:
    cli = object.__new__(DatusCLI)
    cli.console = _console()
    cli.plan_mode_active = True
    cli.input_mode = InputMode.CHAT
    cli.tui_app = None
    cli._prefill_input = None
    cli.default_agent = ""

    agent_config = MagicMock()
    agent_config.current_datasource = "local_db"
    agent_config.datasource_configs = {"local_db": object(), "warehouse": object()}
    agent_config.services = SimpleNamespace(datasources={})
    agent_config.db_type = "duckdb"
    agent_config.set_active_provider_model = MagicMock()
    cli.agent_config = agent_config

    connector = MagicMock()
    connector.catalog_name = "catalog"
    connector.database_name = "warehouse_db"
    connector.schema_name = "analytics"
    cli.db_manager = MagicMock()
    cli.db_manager.first_conn_with_name.return_value = ("warehouse", connector)
    cli.db_connector = MagicMock()
    cli.cli_context = MagicMock()
    cli.reset_session = MagicMock()
    cli.chat_commands = MagicMock()
    cli.chat_commands.update_chat_node_tools = MagicMock()
    cli.bg_sync = MagicMock()
    cli.session_summarize_commands = MagicMock()
    cli.memory_organize_commands = MagicMock()

    cli.agent_commands = MagicMock()
    cli.context_commands = MagicMock()
    cli.metadata_commands = MagicMock()
    cli.bootstrap_bi_commands = MagicMock()
    cli.bootstrap_commands = MagicMock()
    cli.model_commands = ModelCommands(cli)
    cli.plugin_commands = PluginCommands(cli)
    cli.language_commands = MagicMock()
    cli.effort_commands = MagicMock()
    cli.sandbox_commands = MagicMock()
    cli.init_commands = InitCommands(cli)
    cli.build_kb_commands = BuildKbCommands(cli)
    cli.datasource_commands = DatasourceCommands(cli)
    cli._cmd_help = MagicMock()
    cli._cmd_exit = MagicMock()
    cli._cmd_agent = MagicMock()
    cli._cmd_subagent = MagicMock()
    cli._cmd_mcp = MagicMock()
    cli._cmd_skill = MagicMock()
    cli._cmd_permission = MagicMock()
    cli._cmd_profile = MagicMock()

    cli.commands = {}
    for spec_name, handler in DatusCLI._build_slash_handler_map(cli).items():
        spec = lookup(spec_name)
        if spec is None:
            raise AssertionError(f"Slash handler '{spec_name}' has no registry entry")
        cli.commands[f"/{spec.name}"] = handler
        for alias in spec.aliases:
            cli.commands[f"/{alias}"] = handler
    return cli


def test_cli_slash_commands_route_through_shared_repl_dispatch(tmp_path) -> None:
    cli = _build_core_cli()
    cli.agent_config.project_root = tmp_path
    cli.agent_config.project_name = "core_acceptance"
    cli.agent_config.sub_agent_config.return_value = {}
    cli.agent_config.current_db_config.return_value = SimpleNamespace(
        type="duckdb",
        catalog="",
        database="",
        schema="",
        to_dict=lambda: {"type": "duckdb"},
    )
    cli.cli_context.current_catalog = ""
    cli.cli_context.current_db_name = ""
    cli.cli_context.current_schema = ""

    cmd_type, cmd, args = DatusCLI._parse_command(cli, "/init")
    assert (cmd_type, cmd, args) == (CommandType.SLASH, "/init", "")
    DatusCLI._execute_slash_command(cli, cmd, args)
    cli.chat_commands.execute_chat_command.assert_called_once()
    call = cli.chat_commands.execute_chat_command.call_args
    assert call.args[0].startswith(render_skill_prompt(_INIT_PROMPT, ""))
    assert call.kwargs["plan_mode"] is True
    assert call.kwargs["subagent_name"] is None
    assert call.kwargs["init_context"].root == tmp_path.resolve()

    cmd_type, cmd, args = DatusCLI._parse_command(cli, "/model openai/gpt-5.5")
    assert (cmd_type, cmd, args) == (CommandType.SLASH, "/model", "openai/gpt-5.5")
    DatusCLI._execute_slash_command(cli, cmd, args)
    cli.agent_config.set_active_provider_model.assert_called_once_with("openai", "gpt-5.5")

    cmd_type, cmd, args = DatusCLI._parse_command(cli, "/datasource warehouse")
    assert (cmd_type, cmd, args) == (CommandType.SLASH, "/datasource", "warehouse")
    with (
        patch("datus.configuration.project_config.load_project_override", return_value=None),
        patch("datus.configuration.project_config.save_project_override") as save_override,
    ):
        DatusCLI._execute_slash_command(cli, cmd, args)

    assert cli.agent_config.current_datasource == "warehouse"
    cli.db_manager.first_conn_with_name.assert_called_once_with("warehouse")
    cli.cli_context.update_database_context.assert_called_once_with(
        catalog="catalog",
        db_name="warehouse_db",
        schema="analytics",
    )
    cli.reset_session.assert_called_once_with()
    cli.chat_commands.update_chat_node_tools.assert_called_once_with()
    save_override.assert_called_once()
    saved_override = save_override.call_args.args[0]
    assert saved_override.default_datasource == "warehouse"
    cli.bg_sync.schedule.assert_called_once_with(datasource="warehouse", reason="switch")


def test_bootstrap_bi_routes_to_dashboard_bootstrap_skill() -> None:
    cli = _build_core_cli()
    cli.bootstrap_bi_commands = BootstrapBiCommands(cli)
    cli.commands["/bootstrap-bi"] = cli.bootstrap_bi_commands.cmd

    cmd_type, cmd, args = DatusCLI._parse_command(
        cli,
        "/bootstrap-bi use Superset profile prod and dashboard 42",
    )
    assert (cmd_type, cmd, args) == (
        CommandType.SLASH,
        "/bootstrap-bi",
        "use Superset profile prod and dashboard 42",
    )

    DatusCLI._execute_slash_command(cli, cmd, args)

    cli.chat_commands.execute_chat_command.assert_called_once_with(
        render_skill_prompt(
            _DASHBOARD_BOOTSTRAP_PROMPT,
            "use Superset profile prod and dashboard 42",
        ),
        plan_mode=True,
        subagent_name=None,
    )


def test_quickstart_documented_repl_entrypoints_stay_routable() -> None:
    """Quickstart REPL commands should remain valid slash/SQL/chat entrypoints."""
    repo_root = Path(__file__).resolve().parents[3]
    quickstart = (repo_root / "docs" / "getting_started" / "Quickstart.md").read_text(encoding="utf-8")
    documented_slash_commands = ("/datasource", "/model", "/init", "/tables")

    for command in documented_slash_commands:
        assert command in quickstart
        spec = lookup(command.removeprefix("/"))
        if spec is None:
            raise AssertionError(f"Quickstart command {command} is missing from slash registry")
        assert spec.name == command.removeprefix("/")

    cli = _build_core_cli()

    parsed = [DatusCLI._parse_command(cli, command) for command in documented_slash_commands]
    assert parsed == [
        (CommandType.SLASH, "/datasource", ""),
        (CommandType.SLASH, "/model", ""),
        (CommandType.SLASH, "/init", ""),
        (CommandType.SLASH, "/tables", ""),
    ]

    # SQL is no longer auto-detected: bare ``desc ...`` is model chat by
    # default, and only executes as SQL once the user opts into SQL mode
    # (Tab on an empty line in the TUI cycles chat → sql → bash).
    assert DatusCLI._parse_command(cli, "desc gold_vs_bitcoin")[0] == CommandType.CHAT
    cli.input_mode = InputMode.SQL
    assert DatusCLI._parse_command(cli, "desc gold_vs_bitcoin")[0] == CommandType.SQL
    cli.input_mode = InputMode.BASH
    assert DatusCLI._parse_command(cli, "git status")[0] == CommandType.BASH
    cli.input_mode = InputMode.CHAT
    assert DatusCLI._parse_command(cli, "Detailed analysis of gold-Bitcoin correlation.")[0] == CommandType.CHAT


@pytest.mark.asyncio
async def test_bootstrap_semantic_modeling_stream_orchestrates_unified_helper() -> None:
    agent_config = SimpleNamespace(
        current_datasource="",
        project_name="acceptance-project",
    )
    calls: list[tuple] = []

    async def fake_semantic_modeling(
        agent_config,
        success_story,
        subject_tree,
        emit,
        *,
        build_mode,
        action_callback,
    ):
        calls.append(
            (
                "semantic_modeling",
                agent_config.current_datasource,
                success_story,
                tuple(subject_tree or ()),
                build_mode,
            )
        )
        action_callback(_action("Dosi semantic layer persisted", action_type="semantic_modeling_saved"))
        return True, "", {"semantic_models": ["subject/semantic_models/local/orders.yml"]}

    with patch(
        "datus.storage.semantic_model.semantic_modeling_init.init_success_story_semantic_modeling_async",
        side_effect=fake_semantic_modeling,
    ):
        actions = [
            action
            async for action in stream_semantic_modeling(
                agent_config,
                datasource="local",
                success_story="/tmp/story.csv",
                subject_tree=["Sales", "Orders"],
                build_mode="overwrite",
            )
        ]

    assert calls == [
        ("semantic_modeling", "local", "/tmp/story.csv", ("Sales", "Orders"), "overwrite"),
    ]
    assert any(action.action_type == "semantic_modeling_saved" for action in actions)


@pytest.mark.asyncio
async def test_bootstrap_semantic_modeling_stream_propagates_expected_failure() -> None:
    agent_config = SimpleNamespace(
        current_datasource="",
        project_name="acceptance-project",
    )

    async def fake_semantic_modeling(
        *_args: object,
        **_kwargs: object,
    ) -> tuple[bool, str, None]:
        return False, "Invalid success-story input.", None

    with patch(
        "datus.storage.semantic_model.semantic_modeling_init.init_success_story_semantic_modeling_async",
        side_effect=fake_semantic_modeling,
    ):
        actions = [
            action
            async for action in stream_semantic_modeling(
                agent_config,
                datasource="local",
                success_story="/tmp/invalid.csv",
            )
        ]

    assert any(
        action.status == ActionStatus.FAILED.value and "Invalid success-story input" in action.messages
        for action in actions
    )
    assert actions[-1].action_id.startswith("complete_")
    assert actions[-1].status == ActionStatus.FAILED.value
