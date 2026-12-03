"""Semantic-model diffs are transient stream content."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor,expected", [(None, False), (0, True)])
@pytest.mark.parametrize("has_node", [False, True])
async def test_completed_turn_resume_only_replays_diff_for_cursor_reconnect(cursor, expected, has_node):
    """Replay transient diffs for explicit cursor reconnects, not ordinary history entry."""
    from datus.api.models.cli_models import (
        IMessageContent,
        SSEDataType,
        SSEEvent,
        SSEMessageData,
        SSEMessagePayload,
    )
    from datus.api.routes.chat_routes import ResumeChatInput, resume_chat
    from datus.api.services.chat_task_manager import ChatTask, ChatTaskManager

    manager = ChatTaskManager()
    task = ChatTask("session-diff", MagicMock(), user_id="user")
    task.status = "completed"
    task.run_id = "run-diff"
    task.node = SimpleNamespace(session_id="llm-diff") if has_node else None
    manager._completed_tasks[task.session_id] = task
    await manager._push_event(
        task,
        SSEEvent(
            id=0,
            event="message",
            data=SSEMessageData(
                type=SSEDataType.CREATE_MESSAGE,
                payload=SSEMessagePayload(
                    message_id="diff",
                    role="assistant",
                    content=[IMessageContent(type="semantic-model-diff", payload={"turnId": "turn", "files": []})],
                ),
            ),
        ),
    )
    response = await resume_chat(
        ResumeChatInput(session_id=task.session_id, source="web", from_event_id=cursor),
        SimpleNamespace(task_manager=manager),
        SimpleNamespace(user_id="user"),
    )
    stream = "".join([chunk async for chunk in response.body_iterator])
    assert ("semantic-model-diff" in stream) is expected
    session_frames = [frame for frame in stream.split("\n\n") if frame.startswith("event: session\n")]
    assert len(session_frames) == int(has_node)
    for frame in session_frames:
        session = json.loads(frame.split("data: ", 1)[1])
        assert (session["session_id"], session["llm_session_id"], session["run_id"]) == (
            task.session_id,
            "llm-diff",
            task.run_id,
        )
