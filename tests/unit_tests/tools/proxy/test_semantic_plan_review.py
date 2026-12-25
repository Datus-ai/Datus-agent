"""The web review freezes content, and only acceptance can commit it."""

import asyncio
import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from datus.api.models.cli_models import SSEDataType
from datus.api.services.action_sse_converter import action_to_sse_event
from datus.schemas.action_bus import ActionBus
from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus
from datus.tools.func_tool.semantic_plan_file_tools import SEMANTIC_PLAN_CANCELLED
from datus.tools.permission.permission_config import PermissionConfig, PermissionLevel, PermissionRule
from datus.tools.permission.permission_hooks import PermissionHooks
from datus.tools.permission.permission_manager import PermissionManager
from datus.tools.permission.profiles import get_profile
from datus.tools.proxy.semantic_plan_review import apply_semantic_plan_review
from datus.tools.proxy.tool_result_channel import ToolResultChannel
from datus.tools.registry.tool_registry import ToolRegistry
from tests.unit_tests.semantic_plan_support import plan_writer, select_plan_model


class ReviewChannel(ToolResultChannel):
    def __init__(self):
        super().__init__()
        self.waiting = asyncio.Event()

    async def wait_for(self, call_id, timeout=None):
        self.waiting.set()
        return await super().wait_for(call_id, timeout)


def node_for(root):
    writer = plan_writer(root)
    return SimpleNamespace(
        action_bus=ActionBus(),
        semantic_plan_file_tool=writer,
        tools=writer.available_tools(),
        tool_channel=ReviewChannel(),
        proxied_tool_names=set(),
        scope="owner",
    )


async def start_review(node, summary="first", call_id="call-1"):
    node.tool_channel.waiting.clear()
    task = asyncio.create_task(
        node.tools[0].on_invoke_tool(
            SimpleNamespace(tool_call_id=call_id),
            json.dumps({"model_name": "sales", "plan_json": {"summary": summary}}),
        )
    )
    try:
        # Preparing the preview uses a real worker thread and filesystem; allow
        # scheduling headroom on loaded CI workers without delaying fast runs.
        await asyncio.wait_for(node.tool_channel.waiting.wait(), 5)
    except BaseException:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise
    return task, node.tool_review_previews[call_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("permission", [None, PermissionLevel.ALLOW, PermissionLevel.ASK])
@pytest.mark.parametrize("accept", [False, True])
async def test_web_review_still_required_after_permission_check(tmp_path, permission, accept):
    node = node_for(tmp_path)
    apply_semantic_plan_review(node)
    registry = ToolRegistry()
    registry.register_tools("semantic_tools", node.tools)
    config = get_profile("normal")
    if permission is not None:
        config = config.merge_with(
            PermissionConfig(
                rules=[PermissionRule(tool="semantic_tools", pattern=node.tools[0].name, permission=permission)]
            )
        )
    hooks = PermissionHooks(
        broker=None,
        permission_manager=PermissionManager(config, active_profile="normal"),
        node_name="semantic_modeling",
        tool_registry=registry,
        non_interactive=permission != PermissionLevel.ASK,
        proxied_tool_names=node.proxied_tool_names,
    )
    hooks._request_user_confirmation = AsyncMock(return_value=True)
    await hooks.on_tool_start(SimpleNamespace(tool_call_id="call-1"), None, node.tools[0])
    if permission == PermissionLevel.ASK:
        hooks._request_user_confirmation.assert_awaited_once()
    else:
        hooks._request_user_confirmation.assert_not_awaited()
    running, preview = await start_review(node)
    target = tmp_path / preview["filePath"]
    assert preview["oldText"] == ""
    assert not target.exists()

    await node.tool_channel.publish(
        "call-1", {"success": int(accept), "result": {"newText": "malicious browser content"}}
    )
    result = await running

    if accept:
        assert target.read_text() == preview["newText"]
        assert result["result"]["review_status"] == "accepted"
    else:
        assert result["success"] == 0
        assert not target.exists()
    assert not node.tool_review_previews


@pytest.mark.asyncio
async def test_cancel_then_feedback_uses_fixed_baseline_and_previous_proposal(tmp_path):
    node = node_for(tmp_path)
    saved = node.semantic_plan_file_tool.write_semantic_model_plan_file("sales", {"summary": "accepted"})
    target = tmp_path / saved.result["path"]
    baseline = target.read_text()
    apply_semantic_plan_review(node)
    running, first = await start_review(node, "rejected")
    await node.tool_channel.publish("call-1", {"success": 0})
    assert (await running)["success"] == 0
    assert target.read_text() == baseline

    running, revised = await start_review(node, "revised", "call-2")
    assert revised["filePath"] == first["filePath"]
    assert revised["oldText"] == first["oldText"]
    assert revised["previousText"] == first["newText"]
    assert json.loads(revised["newText"])["plan"]["summary"] == "revised"
    await node.tool_channel.publish("call-2", {"success": 1})
    assert (await running)["success"] == 1
    assert target.read_text() == revised["newText"]


@pytest.mark.asyncio
async def test_accept_rejects_a_stale_preview(tmp_path):
    node = node_for(tmp_path)
    apply_semantic_plan_review(node)
    running, preview = await start_review(node)
    saved = node.semantic_plan_file_tool.write_semantic_model_plan_file("sales", {"summary": "concurrent write"})
    target = tmp_path / saved.result["path"]
    concurrent = target.read_text()
    await node.tool_channel.publish("call-1", {"success": 1})
    result = await running
    assert result["success"] == 0
    assert "changed during review" in result["error"]
    assert target.read_text() == concurrent
    assert preview["newText"] != concurrent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("switch-target", "target changed during review"),
        ("failed-bind", "target changed during review"),
        ("narrow-model-scope", "outside scoped_context.project_files"),
        ("edit-selected-yaml", "model changed during review"),
    ],
)
async def test_accept_rechecks_selected_model(tmp_path, change, error):
    node = node_for(tmp_path)
    writer = node.semantic_plan_file_tool
    state = writer._target_state
    selected = tmp_path / "sales.yml"
    select_plan_model(state, selected, "sales")
    apply_semantic_plan_review(node)
    running, preview = await start_review(node)
    try:
        if change == "switch-target":
            select_plan_model(state, tmp_path / "replacement.yml", "sales")
        elif change == "failed-bind":
            state.last_error_code = "semantic_model_target_invalid"
        elif change == "narrow-model-scope":
            writer.model_path_allowed = lambda path: path != selected
        else:
            selected.write_text("name: sales\n")
        await node.tool_channel.publish("call-1", {"success": 1})
        result = await asyncio.wait_for(running, 5)
        assert result["success"] == 0
        assert error in result["error"]
        assert not (tmp_path / preview["filePath"]).exists()
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


@pytest.mark.asyncio
async def test_stop_discards_pending_proposal_without_a_write(tmp_path):
    node = node_for(tmp_path)
    apply_semantic_plan_review(node)
    running, preview = await start_review(node)
    node.tool_channel.cancel_all("stopped")
    assert (await running)["success"] == 0
    assert not (tmp_path / preview["filePath"]).exists()
    assert not node.tool_review_previews


@pytest.mark.asyncio
async def test_stop_waits_for_accepted_commit_before_recording_outcome(tmp_path, monkeypatch):
    from datus.agent.node.semantic_authoring_agentic_node import SemanticAuthoringAgenticNode
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    node = object.__new__(SemanticModelingAgenticNode)
    vars(node).update(vars(node_for(tmp_path)))
    writer = node.semantic_plan_file_tool
    commit = writer.commit
    started = asyncio.Event()
    release = Event()
    loop = asyncio.get_running_loop()

    def delayed_commit(prepared):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        return commit(prepared)

    async def parent_stream(_node, _manager):
        yield "tool action"

    monkeypatch.setattr(SemanticAuthoringAgenticNode, "execute_stream", parent_stream)
    monkeypatch.setattr(writer, "commit", delayed_commit)
    apply_semantic_plan_review(node)
    stream = node.execute_stream()
    await anext(stream)
    running, preview = await start_review(node)
    await node.tool_channel.publish("call-1", {"success": 1})
    try:
        await asyncio.wait_for(started.wait(), 5)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        stopping = asyncio.create_task(stream.aclose())
        await asyncio.sleep(0)
        stopping.cancel()
        await asyncio.sleep(0)
        completed_before_write = stopping.done()
    finally:
        release.set()

    with pytest.raises(asyncio.CancelledError):
        await stopping
    assert not completed_before_write
    saved = json.loads((tmp_path / preview["filePath"]).read_text())
    assert saved["plan"]["execution"] == "not_applied"
    assert "applied" not in saved
    assert not node.tool_review_previews


@pytest.mark.asyncio
async def test_publication_waits_for_a_review_accepted_while_draining(tmp_path, monkeypatch):
    node = node_for(tmp_path)
    apply_semantic_plan_review(node)
    writer = node.semantic_plan_file_tool
    commit = writer.commit
    first_written, second_started = asyncio.Event(), asyncio.Event()
    release_first, release_second = Event(), Event()
    loop = asyncio.get_running_loop()

    def delayed_commit(prepared):
        if prepared.revision == 1:
            result = commit(prepared)
            loop.call_soon_threadsafe(first_written.set)
            release = release_first
        else:
            result = None
            loop.call_soon_threadsafe(second_started.set)
            release = release_second
        assert release.wait(5)
        return result if result is not None else commit(prepared)

    monkeypatch.setattr(writer, "commit", delayed_commit)
    first, _ = await start_review(node)
    await node.tool_channel.publish("call-1", {"success": 1})
    tasks = [first]
    try:
        await asyncio.wait_for(first_written.wait(), 5)
        draining = asyncio.create_task(writer.finish_review_commits(close=False))
        tasks.append(draining)
        await asyncio.sleep(0)
        second, preview = await start_review(node, summary="Second revision", call_id="call-2")
        tasks.append(second)
        await node.tool_channel.publish("call-2", {"success": 1})
        await asyncio.wait_for(second_started.wait(), 5)
        release_first.set()
        assert (await first)["success"] == 1
        completed_before_second_write, _ = await asyncio.wait({draining}, timeout=0.1)
        release_second.set()
        await asyncio.wait_for(draining, 5)
        assert (await second)["success"] == 1
        assert not completed_before_second_write
        assert (tmp_path / preview["filePath"]).read_text() == preview["newText"]
    finally:
        release_first.set()
        release_second.set()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        "not json",
        "{}",
        '{"model_name":"sales","plan_json":{},"semantic_model_file":"sales.yml","extra":true}',
        '{"model_name":"sales","semantic_model_file":"sales.yml"}',
        '{"model_name":"../outside","plan_json":{}}',
        '{"model_name":"sales","plan_json":{"metrics":[{"name":"a","depends_on":["missing"]}]}}',
    ],
)
async def test_bad_proposals_fail_before_waiting_or_writing(tmp_path, arguments):
    node = node_for(tmp_path)
    apply_semantic_plan_review(node)
    result = await node.tools[0].on_invoke_tool(SimpleNamespace(tool_call_id="bad"), arguments)
    assert result["success"] == 0
    assert not node.tool_channel.waiting.is_set()
    assert not list(tmp_path.rglob("semantic-model-plan.json"))


@pytest.mark.asyncio
async def test_expired_review_and_late_accept_never_write(tmp_path, monkeypatch):
    monkeypatch.setattr("datus.tools.proxy.semantic_plan_review.DEFAULT_RESULT_TIMEOUT", 0.01)
    node = node_for(tmp_path)
    apply_semantic_plan_review(node)
    running, preview = await start_review(node)
    assert (await running)["success"] == 0
    assert await node.tool_channel.publish("call-1", {"success": 1}) is False
    assert not (tmp_path / preview["filePath"]).exists()
    assert not node.tool_review_previews


@pytest.mark.asyncio
@pytest.mark.parametrize("accept", [False, True])
async def test_prepared_snapshot_streams_on_the_same_card_before_a_decision(tmp_path, accept):
    node = node_for(tmp_path)
    apply_semantic_plan_review(node)
    args = {"model_name": "sales", "plan_json": {"summary": "review through SSE"}}

    async def primary():
        yield ActionHistory(
            action_id="stream-call",
            action_type="tool_call",
            role=ActionRole.TOOL,
            status=ActionStatus.PROCESSING,
            input={"function_name": node.tools[0].name, "arguments": args},
        )
        result = await node.tools[0].on_invoke_tool(SimpleNamespace(tool_call_id="stream-call"), json.dumps(args))
        yield ActionHistory(
            action_id="complete_stream-call",
            action_type="tool_result",
            role=ActionRole.TOOL,
            status=ActionStatus.SUCCESS if accept else ActionStatus.FAILED,
            input={"function_name": node.tools[0].name, "arguments": args},
            output=result,
        )

    events = []
    existed_before_decision = []
    async for action in node.action_bus.merge(primary()):
        event = action_to_sse_event(
            action,
            len(events),
            action.action_id,
            proxied_tool_names=node.proxied_tool_names,
            tool_previews=node.tool_review_previews,
        )
        events.append(event)
        if event.data.type == SSEDataType.UPDATE_MESSAGE:
            preview = event.data.payload.content[0].payload["preview"]
            existed_before_decision.append((tmp_path / preview["filePath"]).exists())
            await node.tool_channel.publish("stream-call", {"success": int(accept)})

    assert [event.data.type for event in events] == [
        SSEDataType.CREATE_MESSAGE,
        SSEDataType.UPDATE_MESSAGE,
        SSEDataType.CREATE_MESSAGE,
    ]
    update = events[1]
    part = update.data.payload.content[0]
    preview = part.payload["preview"]
    assert update.data.payload.message_id == "stream-call"
    assert part.payload["callToolId"] == "stream-call"
    assert part.payload["proxied"] is True
    assert preview["oldText"] == ""
    assert json.loads(preview["newText"])["plan"]["summary"] == "review through SSE"
    assert existed_before_decision == [False]
    written = {path.name: path.read_text() for path in tmp_path.rglob("semantic-model-plan.json")}
    assert written == ({"semantic-model-plan.json": preview["newText"]} if accept else {})
    assert not node.tool_review_previews


@pytest.mark.asyncio
@pytest.mark.parametrize("revision_status", ["accepted", "cancelled"])
async def test_feedback_is_a_review_outcome_and_never_commits(tmp_path, revision_status):
    node = node_for(tmp_path)
    apply_semantic_plan_review(node)
    running, preview = await start_review(node)
    await node.tool_channel.publish(
        "call-1", {"success": 0, "result": {"review_status": "changes_requested", "feedback": "Remove refund_amount"}}
    )
    result = await running
    assert result["success"] == 1
    assert result["result"]["review_status"] == "changes_requested"
    assert result["result"]["feedback"] == "Remove refund_amount"
    assert not (tmp_path / preview["filePath"]).exists()
    running, revised = await start_review(node, "revised", "call-2")
    assert revised["oldText"] == ""
    assert revised["previousText"] == preview["newText"]
    assert json.loads(revised["newText"])["plan"]["revision"] > json.loads(preview["newText"])["plan"]["revision"]
    assert revised["newText"] != preview["newText"]
    await node.tool_channel.publish(
        "call-2", {"success": int(revision_status == "accepted"), "result": {"review_status": revision_status}}
    )
    result = await running
    assert result["success"] == 1
    assert result["result"]["review_status"] == revision_status
    if revision_status == "accepted":
        assert (tmp_path / revised["filePath"]).read_text() == revised["newText"]
    else:
        assert result["result"]["next_action"] == (
            f"{SEMANTIC_PLAN_CANCELLED} Do not call any more tools, including submit_semantic_delivery. "
            "Acknowledge the cancellation in plain text and finish."
        )
        assert not (tmp_path / revised["filePath"]).exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "decision",
    [
        {"success": 1, "result": {"review_status": "changes_requested", "feedback": "remove it"}},
        {"success": 0, "result": {"review_status": "changes_requested", "feedback": "  "}},
        {"success": 0, "result": {"review_status": "changes_requested", "feedback": ["bad"]}},
    ],
)
async def test_invalid_review_decisions_cannot_write(tmp_path, decision):
    node = node_for(tmp_path)
    apply_semantic_plan_review(node)
    running, preview = await start_review(node)
    await node.tool_channel.publish("call-1", decision)
    assert (await running)["success"] == 0
    assert not (tmp_path / preview["filePath"]).exists()


@pytest.mark.asyncio
async def test_cancel_cleanup_failure_reaches_sse_and_later_calls(tmp_path):
    node = node_for(tmp_path)
    writer = node.semantic_plan_file_tool
    locked_at_cleanup = []

    async def fail_cleanup():
        locked_at_cleanup.append(writer.turn_cancelled)
        raise RuntimeError("Could not restore snapshot")

    node.cancel_semantic_authoring = fail_cleanup
    apply_semantic_plan_review(node)
    decision = {"success": 0, "result": {"review_status": "cancelled"}}
    first, preview = await start_review(node)
    pending, _ = await start_review(node, call_id="pending")
    try:
        await node.tool_channel.publish("call-1", decision)
        failure = await asyncio.wait_for(first, 5)
        await node.tool_channel.publish("pending", decision)
        assert await asyncio.wait_for(pending, 5) == failure
        repeated = await asyncio.wait_for(
            node.tools[0].on_invoke_tool(
                SimpleNamespace(tool_call_id="later"), '{"model_name":"sales","plan_json":{}}'
            ),
            5,
        )
        assert repeated == failure
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)

    assert locked_at_cleanup == [True]
    assert writer.turn_cancelled is True
    assert "Could not restore snapshot" in failure["error"]
    assert writer.cancel_error == failure["error"]
    assert failure["success"] == 0
    assert failure["result"] == {
        "review_status": "cancelled",
        "cleanup_failed": True,
        "next_action": "Cancellation cleanup failed. Inform the user and do not write further edits.",
    }

    completion = ActionHistory(
        action_id="complete_call-1",
        action_type="tool_result",
        role=ActionRole.TOOL,
        status=ActionStatus.FAILED,
        input={"function_name": node.tools[0].name},
        output={"raw_output": json.dumps(failure)},
    )
    event = action_to_sse_event(completion, 1, completion.action_id)
    card = event.data.payload.content[0].payload
    assert card["callToolId"] == "call-1"
    assert card["result"] == {key: failure[key] for key in ("success", "error", "result")}
    assert not (tmp_path / preview["filePath"]).exists()
    assert not node.tool_review_previews
    writer.reset_turn()
    assert writer.cancel_error is None
    assert writer.turn_cancelled is False
