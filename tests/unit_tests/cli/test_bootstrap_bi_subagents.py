# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unit tests for :mod:`datus.cli.bootstrap_bi_subagents`."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from datus.cli.bootstrap_bi_subagents import (
    build_sub_agent_name,
    normalize_identifier,
    stream_bi_save_subagents,
)
from datus.schemas.action_history import ActionRole, ActionStatus
from datus.schemas.agent_models import ScopedContext, SubAgentConfig

# ─────────────────────────────────────────────────────────────────
# normalize_identifier / build_sub_agent_name
# ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Sales Overview", "sales_overview"),
        ("  multi   whitespace  ", "multi_whitespace"),
        ("销量看板", "销量看板"),
        ("MixedCJK与English", "mixedcjk_与_english"),
        ("", "fb"),
        ("@@@***", "fb"),
    ],
)
def test_normalize_identifier_handles_ascii_and_cjk(raw: str, expected: str) -> None:
    assert normalize_identifier(raw, fallback="fb") == expected


def test_normalize_identifier_max_words_truncates() -> None:
    assert normalize_identifier("one two three four", max_words=2) == "one_two"


def test_build_sub_agent_name_combines_platform_and_dashboard() -> None:
    assert build_sub_agent_name("Superset", "Quarterly Sales Overview") == "superset_quarterly_sales_overview"


def test_build_sub_agent_name_falls_back_when_input_blank() -> None:
    name = build_sub_agent_name("", "")
    assert name == "bi_dashboard"
    assert name[0].isalpha()


def test_build_sub_agent_name_prefixes_when_starts_with_digit() -> None:
    # Digit-only platform produces a leading-digit token; helper prepends ``dashboard_``.
    assert build_sub_agent_name("123", "456").startswith("dashboard_")


# ─────────────────────────────────────────────────────────────────
# parse_subject_path_for_metrics
# ─────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────
# dedupe_values / clean_comment_text
# ─────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────
# qualify_table_names
# ─────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────
# ensure_file_name / write_chart_sql_files / write_metrics_csv
# ─────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────
# stream_bi_save_subagents
# ─────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_stream_bi_save_subagents_persists_two_configs() -> None:
    saved: list[SubAgentConfig] = []

    manager = MagicMock()
    manager.save_agent.side_effect = lambda cfg, previous_name=None: saved.append(cfg) or {}
    manager.list_agents.return_value = {
        "chat": {},
        "superset_sales": {},
        "superset_sales_attribution": {},
    }

    cli = SimpleNamespace(available_subagents={"existing"})
    agent_config = SimpleNamespace(agentic_nodes={})

    actions = []
    async for a in stream_bi_save_subagents(
        agent_config,
        sub_agent_name="superset_sales",
        description="Sales overview",
        scoped_context=ScopedContext(tables="t"),
        sub_agent_manager=manager,
        cli_ref=cli,
    ):
        actions.append(a)

    # outer + 2 persist_yaml + subagent_complete + terminal == 5 actions
    assert len(actions) == 5
    persist_actions = [a for a in actions if a.action_type == "persist_yaml"]
    assert len(persist_actions) == 2
    assert all(a.status == ActionStatus.SUCCESS.value for a in persist_actions)
    assert {cfg.system_prompt for cfg in saved} == {"superset_sales", "superset_sales_attribution"}

    # Terminal SUCCESS, agentic_nodes refreshed, cli set updated.
    assert actions[-1].status == ActionStatus.SUCCESS.value
    assert "superset_sales" in agent_config.agentic_nodes
    assert "chat" not in cli.available_subagents
    assert "superset_sales" in cli.available_subagents


@pytest.mark.asyncio
async def test_stream_bi_save_subagents_marks_failure_when_persist_raises() -> None:
    def _raise(_cfg, previous_name=None):
        raise RuntimeError("disk full")

    manager = MagicMock()
    manager.save_agent.side_effect = _raise
    manager.list_agents.return_value = {}

    actions = []
    async for a in stream_bi_save_subagents(
        SimpleNamespace(agentic_nodes={}),
        sub_agent_name="super_agent",
        description="d",
        scoped_context=ScopedContext(),
        sub_agent_manager=manager,
        cli_ref=None,
    ):
        actions.append(a)

    persist_actions = [a for a in actions if a.action_type == "persist_yaml"]
    assert len(persist_actions) == 2
    assert all(a.status == ActionStatus.FAILED.value for a in persist_actions)
    assert all("disk full" in a.messages for a in persist_actions)
    assert actions[-1].status == ActionStatus.FAILED.value


@pytest.mark.asyncio
async def test_stream_bi_save_subagents_tolerates_list_agents_failure() -> None:
    manager = MagicMock()
    manager.save_agent.return_value = {}
    manager.list_agents.side_effect = RuntimeError("config locked")

    cli = SimpleNamespace(available_subagents={"existing"})
    agent_config = SimpleNamespace(agentic_nodes={"prior": {}})

    actions = [
        a
        async for a in stream_bi_save_subagents(
            agent_config,
            sub_agent_name="superset_x",
            description="d",
            scoped_context=ScopedContext(),
            sub_agent_manager=manager,
            cli_ref=cli,
        )
    ]
    # Persist actions still SUCCESS; list_agents failure is swallowed.
    assert all(a.status == ActionStatus.SUCCESS.value for a in actions if a.action_type == "persist_yaml")
    assert agent_config.agentic_nodes == {"prior": {}}  # unchanged
    assert cli.available_subagents == {"existing"}  # unchanged
    assert actions[-1].status == ActionStatus.SUCCESS.value


# Smoke: assistant role on outer task message.
@pytest.mark.asyncio
async def test_stream_bi_save_subagents_outer_role_is_tool() -> None:
    manager = MagicMock()
    manager.save_agent.return_value = {}
    manager.list_agents.return_value = {}
    actions = [
        a
        async for a in stream_bi_save_subagents(
            SimpleNamespace(agentic_nodes={}),
            sub_agent_name="x",
            description="d",
            scoped_context=ScopedContext(),
            sub_agent_manager=manager,
            cli_ref=None,
        )
    ]
    outer = actions[0]
    assert outer.action_type == "task"
    assert outer.role == ActionRole.TOOL.value
    assert outer.input["type"] == "save_subagents"
