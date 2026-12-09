"""Running turns must re-evaluate pending gates without replaying tool effects."""

import asyncio
import json
from contextlib import aclosing
from types import SimpleNamespace

import pytest

from datus.cli.execution_state import InteractionBroker
from datus.schemas.interaction_event import InteractionEvent
from datus.tools.permission.live_profile import LivePermissionProfile
from datus.tools.permission.permission_hooks import PermissionHooks
from datus.tools.permission.permission_manager import PermissionManager
from datus.tools.permission.profiles import get_profile
from datus.tools.registry.tool_registry import ToolRegistry


def setup_gate(profile="normal", raw=None):
    config = SimpleNamespace(_raw_permissions=raw or {}, active_profile_name="normal")
    live = LivePermissionProfile(config, profile)
    manager = PermissionManager(global_config=get_profile(profile), active_profile=profile)
    live.register(manager)
    broker = InteractionBroker()
    registry = ToolRegistry({"upsert_osi_metrics": "semantic_tools"})
    hooks = PermissionHooks(broker, manager, "chat", registry)
    ctx = SimpleNamespace(tool_arguments=json.dumps({"path": "subject/semantic_models/fitness.yml"}))
    return live, manager, broker, hooks, ctx


@pytest.mark.asyncio
async def test_switch_releases_pending_write_and_does_not_answer_unrelated_questions():
    live, manager, broker, hooks, ctx = setup_gate()
    question = asyncio.create_task(
        broker.request([InteractionEvent(title="Question", content="Which metric?", allow_free_text=True)])
    )
    ordinary = await broker._output_queue.get()
    gate = asyncio.create_task(hooks.on_tool_start(ctx, None, SimpleNamespace(name="upsert_osi_metrics")))
    permission = await asyncio.wait_for(broker._output_queue.get(), 1)
    assert broker.is_pending(permission.action_id)

    live.switch("dangerous")
    await asyncio.wait_for(gate, 1)

    assert not broker.is_pending(permission.action_id)
    assert broker.is_pending(ordinary.action_id)
    assert not question.done()
    rechecked = await broker._output_queue.get()
    assert rechecked.output == {"resolution": "permission_mode_changed"}
    assert manager._session_approvals == {}
    await broker.submit(ordinary.action_id, [["recovery"]])
    assert await question == [["recovery"]]


@pytest.mark.asyncio
async def test_running_and_future_children_inherit_switch_but_other_runs_do_not():
    live, parent, _, _, _ = setup_gate()
    child = PermissionManager(global_config=get_profile("normal"))
    live.register(child)
    other, other_manager, _, _, _ = setup_gate()
    parent.approve_for_session("semantic_tools", "upsert_osi_metrics")
    live.switch("dangerous")
    assert parent.active_profile == child.active_profile == "dangerous"
    future = PermissionManager(global_config=get_profile("normal"))
    live.register(future)
    assert future.active_profile == "dangerous"
    assert other.profile == other_manager.active_profile == "normal"
    assert live.agent_config.active_profile_name == "normal"
    live.switch("normal")
    assert parent.active_profile == child.active_profile == future.active_profile == "normal"
    assert not parent._session_approvals


@pytest.mark.asyncio
async def test_downgrade_restores_write_confirmation_and_cancel_cleans_gate():
    live, _, broker, hooks, ctx = setup_gate("dangerous")
    tool = SimpleNamespace(name="upsert_osi_metrics")
    await hooks.on_tool_start(ctx, None, tool)
    live.switch("normal")
    gate = asyncio.create_task(hooks.on_tool_start(ctx, None, tool))
    permission = await asyncio.wait_for(broker._output_queue.get(), 1)
    assert not gate.done()
    gate.cancel()
    with pytest.raises(asyncio.CancelledError):
        await gate
    assert not broker.is_pending(permission.action_id)


@pytest.mark.asyncio
async def test_explicit_ask_survives_switch_instead_of_blanket_approval():
    raw = {"rules": [{"tool": "semantic_tools", "pattern": "upsert_osi_metrics", "permission": "ask"}]}
    live, _, broker, hooks, ctx = setup_gate(raw=raw)
    gate = asyncio.create_task(hooks.on_tool_start(ctx, None, SimpleNamespace(name="upsert_osi_metrics")))
    first = await asyncio.wait_for(broker._output_queue.get(), 1)
    live.switch("dangerous")
    retired = await asyncio.wait_for(broker._output_queue.get(), 1)
    second = await asyncio.wait_for(broker._output_queue.get(), 1)
    assert retired.action_id == first.action_id
    assert broker.is_pending(second.action_id)
    await broker.submit(second.action_id, [["y"]])
    await asyncio.wait_for(gate, 1)


@pytest.mark.asyncio
async def test_failed_switch_restores_every_manager_and_existing_session_grants():
    from unittest.mock import patch

    live, parent, _, _, _ = setup_gate()
    child = PermissionManager(global_config=get_profile("normal"))
    live.register(child)
    for manager in (parent, child):
        manager.approve_for_session("semantic_tools", "upsert_osi_metrics")
    configs = {manager: manager.global_config for manager in (parent, child)}
    generation, notification = live.watch()
    original = child.switch_profile

    def fail_after_rebuild(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("broken plugin")

    with patch.object(child, "switch_profile", side_effect=fail_after_rebuild):
        with pytest.raises(RuntimeError, match="broken plugin"):
            live.switch("dangerous")

    assert live.profile == "normal"
    assert live.generation == generation
    assert not notification.done()
    live.unwatch(notification)
    for manager in (parent, child):
        assert manager.active_profile == "normal"
        assert manager.global_config is configs[manager]
        assert manager._session_approvals


@pytest.mark.asyncio
async def test_switch_wakes_watchers_on_multiple_event_loops():
    live, _, _, _, _ = setup_gate()
    generation, local = live.watch()
    loop = asyncio.get_running_loop()
    ready = asyncio.Event()

    async def wait_on_other_loop():
        remote_generation, notification = live.watch()
        loop.call_soon_threadsafe(ready.set)
        await asyncio.wait_for(notification, 2)
        return remote_generation

    remote = asyncio.create_task(asyncio.to_thread(lambda: asyncio.run(wait_on_other_loop(), debug=True)))
    await asyncio.wait_for(ready.wait(), 2)
    await asyncio.to_thread(live.switch, "dangerous")

    await asyncio.wait_for(local, 2)
    assert await remote == generation
    next_generation, next_notification = live.watch()
    assert next_generation == generation + 1
    assert not next_notification.done()
    live.unwatch(next_notification)


@pytest.mark.asyncio
async def test_downgrade_during_gate_cleanup_rechecks_allow(monkeypatch):
    live, _, broker, hooks, ctx = setup_gate("dangerous")
    original_gather = asyncio.gather

    async def downgrade_during_cleanup(*args, **kwargs):
        monkeypatch.setattr(asyncio, "gather", original_gather)
        live.switch("normal")
        return await original_gather(*args, **kwargs)

    monkeypatch.setattr(asyncio, "gather", downgrade_during_cleanup)
    gate = asyncio.create_task(hooks.on_tool_start(ctx, None, SimpleNamespace(name="upsert_osi_metrics")))
    async with aclosing(broker.fetch()) as actions:
        prompt = await asyncio.wait_for(anext(actions), 1)
        assert prompt is not None and broker.is_pending(prompt.action_id)
        assert not gate.done()
        await broker.submit(prompt.action_id, [["y"]])
    await asyncio.wait_for(gate, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("switch_before_grant", [False, True], ids=["current", "retired"])
@pytest.mark.parametrize(
    ("category", "tool_name", "arguments", "choice"),
    [
        ("bash_tools", "bash", {"command": "make test"}, "a"),
        ("bash_tools", "bash", {"command": "make test"}, "p"),
        ("db_tools", "execute_sql", {"sql": "DELETE FROM t"}, "p"),
    ],
)
async def test_prompt_grants_require_current_profile(
    tmp_path, monkeypatch, category, tool_name, arguments, choice, switch_before_grant
):
    live, manager, broker, _, _ = setup_gate()
    hooks = PermissionHooks(broker, manager, "chat", ToolRegistry({tool_name: category}), project_root=str(tmp_path))
    original_request = broker.request

    async def switch_after_answer(*args, **kwargs):
        answer = await original_request(*args, **kwargs)
        # Commit after the answer is delivered but before the gate can write it.
        if switch_before_grant:
            live.switch("dangerous")
        return answer

    monkeypatch.setattr(broker, "request", switch_after_answer)
    ctx = SimpleNamespace(tool_arguments=json.dumps(arguments))
    gate = asyncio.create_task(hooks.on_tool_start(ctx, None, SimpleNamespace(name=tool_name)))
    async with aclosing(broker.fetch()) as actions:
        prompt = await asyncio.wait_for(anext(actions), 1)
        assert await broker.submit(prompt.action_id, [[choice]])
    await asyncio.wait_for(gate, 1)

    assert bool(manager._session_approvals) is not switch_before_grant
    live.switch("auto")

    project_grant = choice == "p" and not switch_before_grant
    assert not manager._session_approvals
    assert manager.has_project_bash_grant("make test:*") is (project_grant and category == "bash_tools")
    assert manager.has_project_sql_grant("delete") is (project_grant and category == "db_tools")
    assert (tmp_path / ".datus" / "config.yml").exists() is project_grant


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_before_submit", [False, True], ids=["after-submit", "before-submit"])
async def test_cancelled_broker_request_resolves_expiry_even_after_submission(cancel_before_submit, caplog):
    broker = InteractionBroker()
    request = asyncio.create_task(broker.request([InteractionEvent(content="Allow?", choices={"y": "Yes"})]))
    async with aclosing(broker.fetch()) as actions:
        prompt = await asyncio.wait_for(anext(actions), 1)
        expiry = broker.watch_expiry(prompt.action_id)
        if cancel_before_submit:
            request.cancel("permission_mode_changed")
        submitted = await broker.submit(prompt.action_id, [["y"]])
        if not cancel_before_submit:
            request.cancel("permission_mode_changed")
        with pytest.raises(asyncio.CancelledError, match="permission_mode_changed"):
            await request
        broker.close()
        published = [action async for action in actions]

    assert expiry.done() and expiry.result() is None
    assert submitted is not cancel_before_submit
    expected_outputs = [] if cancel_before_submit else [{"user_choice": [["y"]]}]
    expected_outputs.append({"resolution": "permission_mode_changed"})
    assert [action.output for action in published] == expected_outputs
    assert published[-1].action_id == prompt.action_id
    assert not any(
        record.exc_info and isinstance(record.exc_info[1], asyncio.InvalidStateError) for record in caplog.records
    )
