import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from datus.api.services.chat_service import ChatService
from datus.api.services.chat_task_manager import ChatTaskManager
from datus.api.services.history_pagination import get_history_content, get_history_page
from datus.models.history_archive import HistoryArchiveReadError
from datus.models.session_fork import SessionNotReady, fork_session
from datus.models.session_manager import SessionManager
from datus.utils.tool_archive import ToolArchive


def turn(n):
    return [{"role": "user", "content": f"question {n}"}, {"role": "assistant", "content": f"answer {n}"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_source", [True, False])
async def test_fork_survives_deletion_and_recompaction(tmp_path, delete_source):
    tm = ChatTaskManager()
    service = ChatService(SimpleNamespace(session_dir=str(tmp_path), datasource_configs={}), task_manager=tm)
    manager = SessionManager(session_dir=str(tmp_path), scope="alice")
    root = Path(manager.session_dir)
    sid, tid = "chat_session_abc", "chat_session_a_longer_id"
    session = manager.get_session(sid)
    data = root / sid / "data"
    archive = ToolArchive("test", sid, base_dir=data)
    marker = archive.archive("saved output", 1, "output")
    (data / "history_1.jsonl").write_text(json.dumps({"result": marker}))
    payload = "large" * 3000
    messages = [
        turn(1)[0],
        {"type": "function_call", "name": "lookup", "call_id": "lookup1", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "lookup1", "output": json.dumps({"success": 1, "result": payload})},
        turn(1)[1],
    ]
    await session.add_items(messages)
    manager.save_user_message_context(sid, {"table_paths": ["orders"]})
    manager.save_session_meta(sid, "execution_context", json.dumps({"datasource": "warehouse"}))
    manager.save_session_meta(sid, "plan_mode", "active")
    manager.save_message_contents(
        sid, {"opening": {"text": "question 1", "parts": [{"type": "markdown", "payload": {"content": "question 1"}}]}}
    )
    await session.replace_items([{"role": "assistant", "content": "summary 1"}])
    await session.add_items(turn(2))
    await session.replace_items([{"role": "assistant", "content": f"summary 2 {marker}"}])
    await session.add_items(turn(3))
    child = SessionManager(session_dir=str(root / sid))
    await child.get_session("nested").add_items(turn(50))
    child.close_all_sessions()
    tm._tasks[sid] = SimpleNamespace(user_id="alice")
    assert service.list_sessions("alice").data.sessions[0].is_active
    tm._tasks.clear()
    fork_session(manager, sid, tid, "new title")
    with pytest.raises(FileExistsError):
        fork_session(manager, sid, tid, "another title")
    assert manager.get_session_info(tid)["display_name"] == "new title"
    assert manager.load_session_meta(tid, "plan_mode") is None
    assert manager.load_session_meta(tid, "execution_context") == manager.load_session_meta(sid, "execution_context")
    copied = manager.get_session(tid)
    items = await copied.get_items()
    assert str(root / tid / "data") in items[0]["content"]
    assert str(root / tid / "data") in (root / tid / "data" / "history_1.jsonl").read_text()
    assert next((root / tid / "data").glob("*.txt")).read_text() == "saved output"
    assert len(list((root / tid / "chat-history").glob("*.jsonl"))) == 2
    await session.add_items(turn(4))
    await copied.add_items(turn(5))
    survivor, removed, number = (tid, sid, 5) if delete_source else (sid, tid, 4)
    manager.close_all_sessions()
    manager.delete_session(removed)
    reopened = manager.get_session(survivor)
    assert (await reopened.get_items())[-1]["content"] == f"answer {number}"
    await reopened.add_items(turn(6))
    await reopened.replace_items([{"role": "assistant", "content": "summary 3"}])
    cursor = None
    questions = []
    for _ in range(5):
        page = get_history_page(service, survivor, "alice", 1, cursor)
        questions.extend(m.content[0].payload["content"] for m in page.messages if m.role == "user")
        cursor = page.next_cursor
    assert questions == [f"question {i}" for i in (6, number, 3, 2, 1)]
    assert page.execution_context["datasource"] == "warehouse"
    assert page.messages[0].at_context.table_paths == ["orders"]
    refs = [
        p.payload["result"]["historyContent"]["ref"]
        for m in page.messages
        for p in m.content
        if p.type == "call-tool-result"
    ]
    assert payload in get_history_content(service, survivor, "alice", refs[0])
    nested = SessionManager(session_dir=str(root / survivor))
    assert await nested.get_session("nested").get_items() == turn(50)
    nested.close_all_sessions()
    manager.close_all_sessions()


@pytest.mark.asyncio
async def test_rejects_incomplete_or_damaged_snapshot(tmp_path, monkeypatch):
    manager = SessionManager(session_dir=str(tmp_path))
    session = manager.get_session("chat")
    with pytest.raises(FileNotFoundError):
        fork_session(manager, "missing", "other", "label")
    await session.add_items([turn(1)[0]])
    with pytest.raises(SessionNotReady):
        fork_session(manager, "chat", "other", "label")
    await session.add_items([turn(1)[1]])
    await session.replace_items([{"role": "assistant", "content": "summary"}])

    def fail(*args):
        raise OSError("full")

    with monkeypatch.context() as patch:
        patch.setattr("datus.models.session_fork.os.link", fail)
        with pytest.raises(OSError, match="full"):
            fork_session(manager, "chat", "other", "label")
    assert not (tmp_path / "other").exists()
    next((tmp_path / "chat" / "chat-history").glob("*.jsonl")).write_bytes(b"invalid")
    with pytest.raises(HistoryArchiveReadError):
        fork_session(manager, "chat", "other", "label")
    assert manager.list_sessions() == ["chat"]
    manager.close_all_sessions()


@pytest.mark.asyncio
async def test_late_writes_and_unsafe_paths_never_publish(tmp_path, monkeypatch):
    import datus.models.session_fork as module

    manager = SessionManager(session_dir=str(tmp_path))
    session = manager.get_session("chat")
    await session.add_items(turn(1))
    data = tmp_path / "chat" / "data"
    data.mkdir(parents=True)
    link = data / "bad"
    link.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="Unsafe"):
        fork_session(manager, "chat", "other", "label")
    link.unlink()

    def write(*args):
        manager.save_session_meta("chat", "changed", "true")

    monkeypatch.setattr(module, "_copy_data", write)
    with pytest.raises(SessionNotReady, match="changed"):
        fork_session(manager, "chat", "other", "label")
    assert manager.list_sessions() == ["chat"]
    manager.close_all_sessions()
