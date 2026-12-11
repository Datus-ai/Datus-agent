# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Tests for the /permission slash command handler and legacy /profile alias.

Injects stub picker callables onto the CLI stub so we exercise handler
logic without spinning up prompt_toolkit.
"""

import asyncio
import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from datus.cli.chat_commands import ChatCommands
from datus.cli.repl import DatusCLI
from datus.tools.permission.permission_config import PermissionLevel
from datus.tools.permission.permission_hooks import PermissionHooks
from datus.tools.permission.permission_manager import PermissionManager
from datus.tools.permission.profiles import get_profile
from datus.tools.registry.tool_registry import ToolRegistry


class _FakeCLI:
    """Minimal CLI surface for permission command handler tests.

    Exposes picker callables as instance attributes; ``_cmd_permission``
    reads them via ``self._run_profile_picker(current)`` /
    ``self._run_dangerous_confirm()`` which finds them on the instance
    before falling through to the class method.
    """

    def __init__(self, manager, agent_config, profile_responses, confirm_responses=None):
        self.console = MagicMock()
        self.agent_config = agent_config
        self.active_profile = agent_config.active_profile_name
        self.chat_commands = MagicMock()
        self.chat_commands.current_node = MagicMock()
        self.chat_commands.current_node.permission_manager = manager

        self._profile_responses = list(profile_responses)
        self._confirm_responses = list(confirm_responses or [])
        self.picker_notices = []
        self.picker_calls = 0
        self.confirm_calls = 0

    # Instance-level overrides that the command handler finds via normal
    # attribute lookup before hitting DatusCLI's class methods.
    def _run_profile_picker(self, current, notice=None):
        self.picker_calls += 1
        self.picker_notices.append(notice)
        return self._profile_responses.pop(0)

    def _run_dangerous_confirm(self):
        self.confirm_calls += 1
        return self._confirm_responses.pop(0)


def _make_agent_config(profile: str = "normal"):
    from datus.configuration.agent_config import AgentConfig

    cfg = AgentConfig.__new__(AgentConfig)
    cfg.active_profile_name = "normal"
    cfg._raw_permissions = {}
    cfg.permissions_config = cfg._init_permissions_config({"profile": profile})
    return cfg


def test_profile_switch_to_auto():
    from datus.cli.repl import DatusCLI

    manager = PermissionManager(active_profile="normal")
    manager.approve_for_session("db_tools", "execute_ddl")
    agent_config = _make_agent_config("normal")
    cli = _FakeCLI(manager, agent_config, profile_responses=["auto"])

    DatusCLI._cmd_profile(cli, "")

    assert cli.active_profile == "auto"
    assert manager.active_profile == "auto"
    assert manager._session_approvals == {}
    assert agent_config.active_profile_name == "auto"


def test_permission_switch_to_auto():
    from datus.cli.repl import DatusCLI

    manager = PermissionManager(active_profile="normal")
    agent_config = _make_agent_config("normal")
    cli = _FakeCLI(manager, agent_config, profile_responses=["auto"])

    DatusCLI._cmd_permission(cli, "")

    assert cli.active_profile == "auto"
    assert manager.active_profile == "auto"
    assert agent_config.active_profile_name == "auto"


def test_permission_shortcut_cycles_all_profiles_without_modal_confirmation():
    from datus.cli.repl import DatusCLI

    manager = PermissionManager(active_profile="normal")
    agent_config = _make_agent_config("normal")
    cli = _FakeCLI(manager, agent_config, profile_responses=[])

    DatusCLI._cycle_permission_mode(cli)
    assert cli.active_profile == "auto"
    assert manager.active_profile == "auto"

    DatusCLI._cycle_permission_mode(cli)
    assert cli.active_profile == "dangerous"
    assert manager.active_profile == "dangerous"

    DatusCLI._cycle_permission_mode(cli)
    assert cli.active_profile == "normal"
    assert manager.active_profile == "normal"
    assert cli.picker_calls == 0
    assert cli.confirm_calls == 0


def test_permission_shortcut_does_not_print_to_output_area():
    from datus.cli.repl import DatusCLI

    manager = PermissionManager(active_profile="normal")
    agent_config = _make_agent_config("normal")
    cli = _FakeCLI(manager, agent_config, profile_responses=[])

    DatusCLI._cycle_permission_mode(cli)

    cli.console.print.assert_not_called()


def test_prompt_session_ctrl_p_binding_cycles_permission_mode():
    from prompt_toolkit.keys import Keys

    from datus.cli.repl import DatusCLI

    cli = MagicMock()
    bindings = DatusCLI._create_custom_key_bindings(cli)
    handler = next(binding.handler for binding in bindings.bindings if binding.keys == (Keys.ControlP,))
    event = MagicMock()

    handler(event)

    cli._cycle_permission_mode.assert_called_once_with()
    event.app.invalidate.assert_called_once_with()


def test_profile_alias_shows_warning_in_picker():
    from datus.cli.repl import DatusCLI

    manager = PermissionManager(active_profile="normal")
    agent_config = _make_agent_config("normal")
    cli = _FakeCLI(manager, agent_config, profile_responses=["auto"])

    DatusCLI._cmd_profile(cli, "")

    assert cli.active_profile == "auto"
    assert manager.active_profile == "auto"
    assert cli.picker_notices == ["/profile is deprecated; use /permission instead."]


def test_profile_alias_passes_warning_before_picker_selection():
    from datus.cli.repl import DatusCLI

    class _OrderCLI(_FakeCLI):
        def _run_profile_picker(self, current, notice=None):
            assert notice == "/profile is deprecated; use /permission instead."
            return super()._run_profile_picker(current, notice=notice)

    manager = PermissionManager(active_profile="normal")
    agent_config = _make_agent_config("normal")
    cli = _OrderCLI(manager, agent_config, profile_responses=["auto"])

    DatusCLI._cmd_profile(cli, "")

    assert cli.picker_notices == ["/profile is deprecated; use /permission instead."]


def test_profile_switch_dangerous_requires_confirmation():
    from datus.cli.repl import DatusCLI

    manager = PermissionManager(active_profile="normal")
    agent_config = _make_agent_config("normal")
    cli = _FakeCLI(
        manager,
        agent_config,
        profile_responses=["dangerous"],
        confirm_responses=[True],
    )

    DatusCLI._cmd_profile(cli, "")

    assert cli.active_profile == "dangerous"
    assert manager.active_profile == "dangerous"
    assert cli.picker_calls == 1
    assert cli.confirm_calls == 1


def test_profile_switch_dangerous_cancelled():
    from datus.cli.repl import DatusCLI

    manager = PermissionManager(active_profile="auto")
    agent_config = _make_agent_config("auto")
    cli = _FakeCLI(
        manager,
        agent_config,
        profile_responses=["dangerous"],
        confirm_responses=[False],
    )

    DatusCLI._cmd_profile(cli, "")

    assert cli.active_profile == "auto"
    assert manager.active_profile == "auto"


def test_profile_dialog_cancel_keeps_current():
    from datus.cli.repl import DatusCLI

    manager = PermissionManager(active_profile="auto")
    agent_config = _make_agent_config("auto")
    cli = _FakeCLI(manager, agent_config, profile_responses=[None])

    DatusCLI._cmd_profile(cli, "")

    assert cli.active_profile == "auto"
    assert manager.active_profile == "auto"


def test_profile_select_same_profile_is_noop():
    from datus.cli.repl import DatusCLI

    manager = PermissionManager(active_profile="auto")
    manager.approve_for_session("db_tools", "execute_ddl")
    agent_config = _make_agent_config("auto")
    cli = _FakeCLI(manager, agent_config, profile_responses=["auto"])

    DatusCLI._cmd_profile(cli, "")

    assert cli.active_profile == "auto"
    assert manager.active_profile == "auto"
    assert manager._session_approvals  # not cleared


def test_profile_every_dangerous_transition_reconfirms():
    from datus.cli.repl import DatusCLI

    manager = PermissionManager(active_profile="normal")
    agent_config = _make_agent_config("normal")
    cli = _FakeCLI(
        manager,
        agent_config,
        profile_responses=["dangerous", "auto", "dangerous"],
        confirm_responses=[True, True],
    )

    DatusCLI._cmd_profile(cli, "")
    assert cli.active_profile == "dangerous"
    DatusCLI._cmd_profile(cli, "")
    assert cli.active_profile == "auto"
    DatusCLI._cmd_profile(cli, "")
    assert cli.active_profile == "dangerous"

    assert cli.confirm_calls == 2  # first and third dangerous transitions


def test_profile_no_current_node_still_works():
    from datus.cli.repl import DatusCLI

    agent_config = _make_agent_config("normal")

    class _NoNodeCLI(_FakeCLI):
        def __init__(self):
            self.console = MagicMock()
            self.agent_config = agent_config
            self.active_profile = agent_config.active_profile_name
            self.chat_commands = MagicMock()
            self.chat_commands.current_node = None
            self._profile_responses = ["auto"]
            self._confirm_responses = []
            self.picker_notices = []
            self.picker_calls = 0
            self.confirm_calls = 0

    cli = _NoNodeCLI()
    DatusCLI._cmd_profile(cli, "")

    assert cli.active_profile == "auto"
    assert agent_config.active_profile_name == "auto"


def test_run_profile_picker_delegates_to_picker_app(monkeypatch):
    """``_run_profile_picker`` hands selection off to ``ProfilePickerApp``
    and respects the outer TUI's input-suspension contract when present.
    """
    from datus.cli.repl import DatusCLI

    calls = {"run": 0}

    class _FakePicker:
        def __init__(self, console, current, notice=None):
            assert current == "normal"
            assert notice is None

        def run(self):
            calls["run"] += 1
            return "dangerous"

    monkeypatch.setattr("datus.cli.profile_picker_app.ProfilePickerApp", _FakePicker)

    class _CLIStub:
        console = MagicMock()
        tui_app = None

    result = DatusCLI._run_profile_picker(_CLIStub(), "normal")
    assert result == "dangerous"
    assert calls["run"] == 1


def test_run_dangerous_confirm_delegates_to_confirm_app(monkeypatch):
    """``_run_dangerous_confirm`` is a thin wrapper over ``DangerousConfirmApp``."""
    from datus.cli.repl import DatusCLI

    class _FakeConfirm:
        def __init__(self, console):
            pass

        def run(self):
            return True

    monkeypatch.setattr("datus.cli.profile_picker_app.DangerousConfirmApp", _FakeConfirm)

    class _CLIStub:
        console = MagicMock()
        tui_app = None

    assert DatusCLI._run_dangerous_confirm(_CLIStub()) is True


def test_run_profile_picker_embeds_in_tui_when_loop_active(monkeypatch):
    """When a TUI has an active loop, the picker mounts as an embedded
    panel via ``DatusApp.run_wizard`` instead of running standalone.

    The previous behaviour suspended stdin and ran the picker as a
    full-screen modal; the dual-mode wizard host now keeps the output
    pane visible above the embedded panel.
    """
    from datus.cli.repl import DatusCLI

    wizard_calls = {"factory": None}

    class _FakeTUI:
        _loop = object()  # truthy → embedded path

        def run_wizard(self, factory):
            wizard_calls["factory"] = factory
            return "auto"

    class _FakePicker:
        def __init__(self, console, current, notice=None):
            self.console = console
            self.current = current
            self.notice = notice

        def build_embedded_panel(self, done_future):
            return None  # not invoked; ``run_wizard`` is stubbed above

        def run(self):
            return "should-not-be-called"

    monkeypatch.setattr("datus.cli.profile_picker_app.ProfilePickerApp", _FakePicker)

    class _CLIStub:
        console = MagicMock()
        tui_app = _FakeTUI()

    result = DatusCLI._run_profile_picker(_CLIStub(), "normal")
    assert result == "auto"
    # ``run_wizard`` was handed the picker's ``build_embedded_panel`` method
    # (verifying the exact factory, not just "any truthy value").
    factory = wizard_calls["factory"]
    assert callable(factory)
    assert getattr(factory, "__name__", "") == "build_embedded_panel"


@pytest.mark.parametrize("initial_profile", ["auto", "normal"])
def test_profile_malformed_rules_fails_closed_to_normal(initial_profile):
    """``/permission dangerous`` with a broken rules list must refuse to apply.

    Mirrors startup's fail-closed: expanding permissions while silently
    dropping restrictive user overrides is the worst-case outcome.
    """
    from datus.tools.permission.profiles import build_effective_config

    agent_config = _make_agent_config(initial_profile)
    raw = {"rules": [{"tool": "semantic_tools", "pattern": "upsert_osi_metrics", "permission": "allow"}]}
    agent_config.permissions_config = build_effective_config(initial_profile, raw)
    agent_config._raw_permissions = {
        "profile": initial_profile,
        "rules": [{"tool": "db_tools", "pattern": "x", "permission": "not_a_valid_level"}],
    }

    manager = PermissionManager(global_config=agent_config.permissions_config, active_profile=initial_profile)
    cli = _FakeCLI(manager, agent_config, profile_responses=["dangerous"], confirm_responses=[True])
    cli.chat_commands = ChatCommands(cli)
    cli.chat_commands.current_node = SimpleNamespace(permission_manager=manager)
    stale_config = agent_config.permissions_config

    DatusCLI._cmd_profile(cli, "")

    assert cli.active_profile == agent_config.active_profile_name == manager.active_profile == "normal"
    assert manager.check_permission("semantic_tools", "upsert_osi_metrics", "chat") == PermissionLevel.ASK
    late_child = PermissionManager(global_config=get_profile("dangerous"), active_profile="dangerous")
    manager.live_profile.register(late_child)
    assert late_child.active_profile == "normal"
    assert late_child.check_permission("semantic_tools", "upsert_osi_metrics", "chat") == PermissionLevel.ASK
    stale_child = PermissionManager(global_config=stale_config, active_profile=initial_profile)
    manager.live_profile.register(stale_child)
    assert stale_child.check_permission("semantic_tools", "upsert_osi_metrics", "chat") == PermissionLevel.ASK


def _make_chat_cli(config):
    cli = DatusCLI.__new__(DatusCLI)
    cli.agent_config = config
    cli.active_profile = config.active_profile_name
    cli.scope = None
    cli.console = MagicMock()
    cli.chat_commands = ChatCommands(cli)
    return cli


@pytest.mark.asyncio
async def test_ctrl_p_switches_running_child_gate_and_future_children(real_agent_config, mock_llm_create):
    real_agent_config.permissions_config = real_agent_config._init_permissions_config({"profile": "normal"})
    cli = _make_chat_cli(real_agent_config)
    parent = cli.chat_commands.get_or_create_node()
    task_tool = parent.sub_agent_task_tool
    child = task_tool._create_node("explore")
    manager = child.permission_manager
    broker = child.interaction_broker
    tool = SimpleNamespace(name="upsert_osi_metrics")
    hooks = PermissionHooks(broker, manager, "explore", ToolRegistry({tool.name: "semantic_tools"}))
    ctx = SimpleNamespace(tool_arguments=json.dumps({"path": "subject/semantic_models/fitness.yml"}))

    first = asyncio.create_task(hooks.on_tool_start(ctx, None, tool))
    prompt = await asyncio.wait_for(broker._output_queue.get(), 1)
    assert broker.is_pending(prompt.action_id)

    await asyncio.to_thread(cli._cycle_permission_mode)  # normal -> auto
    await asyncio.to_thread(cli._cycle_permission_mode)  # auto -> dangerous
    await asyncio.wait_for(first, 1)
    assert parent.permission_manager.active_profile == manager.active_profile == "dangerous"
    assert not broker.is_pending(prompt.action_id)
    assert task_tool._create_node("explore").permission_manager.active_profile == "dangerous"

    await asyncio.to_thread(cli._cycle_permission_mode)  # dangerous -> normal
    assert parent.permission_manager.active_profile == manager.active_profile == "normal"
    second = asyncio.create_task(hooks.on_tool_start(ctx, None, tool))
    while True:
        new_prompt = await asyncio.wait_for(broker._output_queue.get(), 1)
        if broker.is_pending(new_prompt.action_id):
            break
    assert not second.done()
    await broker.submit(new_prompt.action_id, [["y"]])
    await asyncio.wait_for(second, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("malformed", [False, True])
async def test_node_publication_reconciles_concurrent_ctrl_p(
    real_agent_config, mock_llm_create, monkeypatch, malformed
):
    raw = {"rules": [{"tool": "semantic_tools", "pattern": "upsert_osi_metrics", "permission": "allow"}]}
    real_agent_config.permissions_config = real_agent_config._init_permissions_config({"profile": "normal", **raw})
    cli = _make_chat_cli(real_agent_config)
    construction_paused = Event()
    resume_construction = Event()
    original_create = cli.chat_commands._create_new_node

    def pause_after_policy_read(*args, **kwargs):
        node = original_create(*args, **kwargs)
        construction_paused.set()
        assert resume_construction.wait(5)
        return node

    monkeypatch.setattr(cli.chat_commands, "_create_new_node", pause_after_policy_read)
    build = asyncio.create_task(asyncio.to_thread(cli.chat_commands.get_or_create_node))
    try:
        assert await asyncio.to_thread(construction_paused.wait, 5)
        if malformed:
            real_agent_config._raw_permissions = {"rules": [{"permission": "invalid"}]}
        await asyncio.wait_for(asyncio.to_thread(cli._cycle_permission_mode), 2)
    finally:
        resume_construction.set()
    node = await asyncio.wait_for(build, 5)

    assert cli.chat_commands.current_node is node
    assert cli.active_profile == node.permission_manager.active_profile == ("normal" if malformed else "auto")
    assert node.permission_manager.check_permission("semantic_tools", "upsert_osi_metrics", "chat") == (
        PermissionLevel.ASK if malformed else PermissionLevel.ALLOW
    )


def test_failed_live_switch_keeps_displayed_profile_and_managers(real_agent_config, mock_llm_create, monkeypatch):
    real_agent_config.permissions_config = real_agent_config._init_permissions_config({"profile": "normal"})
    cli = _make_chat_cli(real_agent_config)
    parent = cli.chat_commands.get_or_create_node()
    child = parent.sub_agent_task_tool._create_node("explore")
    old_config = real_agent_config.permissions_config
    original_switch = child.permission_manager.switch_profile

    def fail_after_rebuild(*args, **kwargs):
        original_switch(*args, **kwargs)
        raise RuntimeError("broken plugin")

    monkeypatch.setattr(child.permission_manager, "switch_profile", fail_after_rebuild)
    cli._cycle_permission_mode()

    assert cli.active_profile == real_agent_config.active_profile_name == "normal"
    assert real_agent_config.permissions_config is old_config
    assert parent.permission_manager.active_profile == child.permission_manager.active_profile == "normal"


def test_profile_picker_returns_none_is_noop():
    from datus.cli.repl import DatusCLI

    manager = PermissionManager(active_profile="normal")
    cli = _FakeCLI(manager, _make_agent_config("normal"), profile_responses=[None])

    DatusCLI._cmd_profile(cli, "")

    # Cancellation path: active profile unchanged, no confirm prompt asked.
    assert cli.active_profile == "normal"
    assert cli.confirm_calls == 0


def test_profile_unknown_selection_is_noop():
    from datus.cli.repl import DatusCLI

    manager = PermissionManager(active_profile="normal")
    cli = _FakeCLI(manager, _make_agent_config("normal"), profile_responses=["bogus"])

    DatusCLI._cmd_profile(cli, "")

    # Unknown profile name hits the guard, prints error, doesn't switch.
    assert cli.active_profile == "normal"


def test_replaced_agent_config_does_not_replay_old_profile_snapshot():
    """Replacing ``cli.agent_config`` (e.g. after reloading ``agent.yml``) must not replay stale overrides."""
    from types import SimpleNamespace

    from datus.cli.chat_commands import ChatCommands
    from datus.cli.repl import DatusCLI
    from datus.tools.permission.permission_config import PermissionLevel

    # Direction 1: normal -> dangerous on old config, then reload stricter normal config.
    old_config = _make_agent_config("normal")
    cli = _FakeCLI(PermissionManager(active_profile="normal"), old_config, profile_responses=[])
    cli.chat_commands = ChatCommands(cli)
    cli.chat_commands.current_node = SimpleNamespace(permission_manager=PermissionManager(active_profile="normal"))

    DatusCLI._switch_permission_profile(cli, "dangerous", confirm_dangerous=False, announce=False)
    assert cli._permission_profile_snapshot == (old_config, "dangerous", None)

    fresh_config = _make_agent_config("normal")
    fresh_config._raw_permissions = {
        "profile": "normal",
        "rules": [{"tool": "db_tools", "pattern": "execute_sql", "permission": "deny"}],
    }
    fresh_config.permissions_config = fresh_config._init_permissions_config(fresh_config._raw_permissions)
    cli.agent_config = fresh_config

    fresh_manager = PermissionManager(global_config=fresh_config.permissions_config, active_profile="normal")
    cli.chat_commands.current_node = SimpleNamespace(permission_manager=fresh_manager)

    assert fresh_manager.active_profile == "normal"
    assert cli.active_profile == "normal"
    assert cli._permission_profile_snapshot is None
    assert fresh_manager.check_permission("db_tools", "execute_sql", "chat") == PermissionLevel.DENY

    # Direction 2: dangerous -> normal on old config, then reload dangerous config.
    old_dangerous = _make_agent_config("dangerous")
    cli_rev = _FakeCLI(PermissionManager(active_profile="dangerous"), old_dangerous, profile_responses=[])
    cli_rev.chat_commands = ChatCommands(cli_rev)
    cli_rev.chat_commands.current_node = SimpleNamespace(
        permission_manager=PermissionManager(active_profile="dangerous")
    )

    DatusCLI._switch_permission_profile(cli_rev, "normal", confirm_dangerous=False, announce=False)
    assert cli_rev.active_profile == "normal"

    reloaded_dangerous = _make_agent_config("dangerous")
    cli_rev.agent_config = reloaded_dangerous
    reloaded_manager = PermissionManager(
        global_config=reloaded_dangerous.permissions_config, active_profile="dangerous"
    )
    cli_rev.chat_commands.current_node = SimpleNamespace(permission_manager=reloaded_manager)

    assert reloaded_manager.active_profile == "dangerous"
    assert cli_rev.active_profile == "dangerous"
    assert cli_rev._permission_profile_snapshot is None
