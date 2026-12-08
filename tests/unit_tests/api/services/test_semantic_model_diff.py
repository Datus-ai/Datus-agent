"""Turn snapshots compare original bytes with final bytes, independent of tools."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from datus.api.services.semantic_model_diff import SemanticModelSnapshot, semantic_model_paths
from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus

MODEL_PATH = "subject/semantic_models/ds/model.yml"


@pytest.mark.parametrize(
    "tool,status,arguments,output,expected",
    [
        ("edit_file", ActionStatus.SUCCESS, json.dumps({"path": MODEL_PATH}), {}, {MODEL_PATH}),
        ("delete_file", ActionStatus.SUCCESS, {"path": MODEL_PATH}, {}, {MODEL_PATH}),
        (
            "write_file",
            ActionStatus.SUCCESS,
            {"path": " ./subject/semantic_models/ds/nested/../model.yml "},
            {},
            {MODEL_PATH},
        ),
        ("write_file", ActionStatus.SUCCESS, {"path": "model.yml"}, {}, set()),
        ("write_file", ActionStatus.SUCCESS, {"path": "subject/semantic_models/../notes.yml"}, {}, set()),
        ("write_file", ActionStatus.SUCCESS, {"path": "subject/semantic_models/ds/notes.md"}, {}, set()),
        ("write_file", ActionStatus.SUCCESS, {}, {}, set()),
        ("write_file", ActionStatus.FAILED, {"path": MODEL_PATH}, {}, set()),
        ("read_file", ActionStatus.SUCCESS, {"path": MODEL_PATH}, {}, set()),
        ("query_metrics", ActionStatus.SUCCESS, {}, {"semantic_model_file": MODEL_PATH}, set()),
        (
            "upsert_osi_metrics",
            ActionStatus.SUCCESS,
            {},
            {"success": 1, "result": {"semantic_model_file": MODEL_PATH, "updated": ["revenue"]}},
            {MODEL_PATH},
        ),
        (
            "upsert_osi_metrics",
            ActionStatus.SUCCESS,
            {"path": MODEL_PATH},
            {"success": 1, "result": {"semantic_model_file": MODEL_PATH, "unchanged": ["revenue"]}},
            set(),
        ),
    ],
)
def test_semantic_diff_paths_from_successful_writes(tmp_path, tool, status, arguments, output, expected):
    action = ActionHistory(
        action_id="complete_call",
        role=ActionRole.TOOL,
        action_type=tool,
        input={"function_name": tool, "arguments": arguments},
        output=output,
        status=status,
    )
    assert semantic_model_paths(action, tmp_path) == expected


@pytest.mark.parametrize(
    "provenance,status,retained,expected",
    [
        ("semantic_modeling", ActionStatus.SUCCESS, False, {MODEL_PATH}),
        ("configurable", ActionStatus.SUCCESS, False, {MODEL_PATH}),
        ("configurable", ActionStatus.FAILED, True, {MODEL_PATH}),
        ("configurable", ActionStatus.FAILED, False, set()),
        ("chat", ActionStatus.SUCCESS, False, set()),
    ],
)
def test_semantic_diff_paths_from_host_completion(tmp_path, provenance, status, retained, expected):
    action = ActionHistory(
        action_id="subagent-complete",
        role=ActionRole.ASSISTANT,
        action_type="semantic_modeling_response",
        input={"_node_class": provenance},
        output={"semantic_models": [MODEL_PATH], "recovery": {"files_retained": retained}},
        status=status,
    )
    assert semantic_model_paths(action, tmp_path) == expected


def test_normalizes_absolute_path_aliases_for_the_same_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(project, target_is_directory=True)
    action = ActionHistory(
        action_id="subagent-complete",
        role=ActionRole.ASSISTANT,
        action_type="semantic_modeling_response",
        input={"_node_class": "semantic_modeling"},
        output={
            "semantic_models": [
                MODEL_PATH,
                str(alias / MODEL_PATH),
                str(project / MODEL_PATH),
                str(tmp_path / "another-project" / MODEL_PATH),
            ]
        },
        status=ActionStatus.SUCCESS,
    )
    assert semantic_model_paths(action, project) == {MODEL_PATH}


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


def test_aggregates_writes_creates_and_deletions(tmp_path):
    """Compare all changed files against the starting bytes, including nested YAML paths."""
    root = tmp_path / "subject" / "semantic_models" / "ds" / "nested" / "models"
    root.mkdir(parents=True)
    model = root / "model.yml"
    model.write_text("metrics: [old, retained]\n")
    removed = root / "removed.yaml"
    removed.write_text("removed\n")
    snapshot = SemanticModelSnapshot.capture(tmp_path)
    model.write_text("metrics: [old, retained, new]\n")
    model.write_text("metrics: [retained, new]\n")
    removed.unlink()
    created = root / "created.yaml"
    created.write_text("new model\n")
    (root / "ignored.json").write_text("{}")

    changes = {change["filePath"]: change for change in snapshot.changes()}
    path = "subject/semantic_models/ds/nested/models/"
    assert changes[path + "model.yml"] == {
        "filePath": path + "model.yml",
        "changeType": "modified",
        "oldText": "metrics: [old, retained]\n",
        "newText": "metrics: [retained, new]\n",
    }
    assert changes[path + "created.yaml"]["oldText"] is None
    assert changes[path + "removed.yaml"]["newText"] is None
    assert len(changes) == 3


def test_no_change_after_rollback_or_create_then_delete(tmp_path):
    """Omit restored bytes and temporary files removed before the turn ends."""
    root = tmp_path / "subject" / "semantic_models" / "ds"
    root.mkdir(parents=True)
    model = root / "model.yml"
    model.write_bytes(b"original\r\n")
    snapshot = SemanticModelSnapshot.capture(tmp_path)
    model.write_text("intermediate")
    model.write_bytes(b"original\r\n")
    created = root / "temporary.yml"
    created.write_text("temporary")
    created.unlink()
    assert snapshot.changes() == []


def test_captures_new_directory_and_distinguishes_empty_file(tmp_path):
    """Treat an empty new YAML file as an addition rather than a missing snapshot."""
    snapshot = SemanticModelSnapshot.capture(tmp_path)
    root = tmp_path / "subject" / "semantic_models" / "ds"
    root.mkdir(parents=True)
    (root / "empty.yml").touch()
    assert snapshot.changes() == [
        {
            "filePath": "subject/semantic_models/ds/empty.yml",
            "changeType": "added",
            "oldText": None,
            "newText": "",
        }
    ]


def test_unreadable_scan_is_not_a_deletion_and_symlinks_are_ignored(tmp_path):
    """Ignore symlinks and suppress incomplete scans instead of inventing deletions."""
    root = tmp_path / "subject" / "semantic_models"
    root.mkdir(parents=True)
    external = tmp_path / "external.yml"
    external.write_text("outside")
    (root / "link.yml").symlink_to(external)
    snapshot = SemanticModelSnapshot.capture(tmp_path)
    assert snapshot.files == {}
    model = root / "invalid.yml"
    model.write_bytes(b"\xff")
    assert snapshot.changes() == []
    assert SemanticModelSnapshot.capture(tmp_path) is None


def test_scan_failure_never_emits_partial_changes(tmp_path, monkeypatch):
    """Suppress a failed directory scan rather than reporting partial file changes."""
    snapshot = SemanticModelSnapshot.capture(tmp_path)

    def fail(_path, *_args, **_kwargs):
        """Simulate an unreadable semantic-model directory."""
        raise PermissionError("cannot enumerate")

    monkeypatch.setattr(Path, "rglob", fail)
    root = tmp_path / "subject" / "semantic_models"
    root.mkdir(parents=True)
    assert snapshot.changes() == []
