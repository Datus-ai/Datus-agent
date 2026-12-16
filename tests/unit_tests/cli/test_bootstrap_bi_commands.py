# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unit tests for :mod:`datus.cli.bootstrap_bi_commands`.

The public slash command delegates to the dashboard-bootstrap skill.
"""

from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from datus.cli.bootstrap_bi_commands import _DASHBOARD_BOOTSTRAP_PROMPT, BootstrapBiCommands
from datus.cli.skill_command_utils import render_skill_prompt

# ─────────────────────────────────────────────────────────────────
# fixtures
# ─────────────────────────────────────────────────────────────────


@pytest.fixture()
def console() -> Console:
    return Console(file=io.StringIO(), force_terminal=False, width=120, log_path=False)


@pytest.fixture()
def agent_config() -> SimpleNamespace:
    return SimpleNamespace(
        db_type="duckdb",
        current_datasource="local",
        agentic_nodes={},
        path_manager=SimpleNamespace(),
        current_db_config=lambda *_a, **_k: SimpleNamespace(catalog="cat", database="db", schema="sch"),
    )


# ─────────────────────────────────────────────────────────────────
# skill-backed slash command
# ─────────────────────────────────────────────────────────────────


def _cli(agent_config, console, *, plan_mode: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        agent_config=agent_config,
        console=console,
        chat_commands=MagicMock(),
        plan_mode_active=plan_mode,
        configuration_manager=None,
    )


def test_cmd_delegates_to_dashboard_bootstrap_skill(agent_config, console) -> None:
    cli = _cli(agent_config, console)
    cmd = BootstrapBiCommands(cli)

    cmd.cmd()

    cli.chat_commands.execute_chat_command.assert_called_once_with(
        render_skill_prompt(_DASHBOARD_BOOTSTRAP_PROMPT, ""),
        plan_mode=False,
        subagent_name=None,
    )
    message = cli.chat_commands.execute_chat_command.call_args.args[0]
    assert 'load_skill(skill_name="dashboard-bootstrap")' in message
    assert "Let the skill decide" in message
    assert "or create dashboard-specific subagents" not in message


def test_cmd_forwards_user_context_and_plan_mode(agent_config, console) -> None:
    cli = _cli(agent_config, console, plan_mode=True)
    cmd = BootstrapBiCommands(cli)

    scope = "Superset profile prod, dashboard 42, run automatically and persist both dashboard subagents"
    cmd.cmd(scope)

    cli.chat_commands.execute_chat_command.assert_called_once_with(
        render_skill_prompt(
            _DASHBOARD_BOOTSTRAP_PROMPT,
            scope,
        ),
        plan_mode=True,
        subagent_name=None,
    )
    prompt = cli.chat_commands.execute_chat_command.call_args.args[0]
    assert "explicitly requested subagents" in prompt


def test_cmd_without_cli_reports_chat_requirement(agent_config, console) -> None:
    cmd = BootstrapBiCommands(agent_config, console)

    cmd.cmd()

    assert "relies on the chat pipeline" in console.file.getvalue()
