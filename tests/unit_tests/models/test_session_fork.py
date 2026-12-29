import hashlib
import json
import os
import uuid
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from datus.api.services.chat_service import ChatService
from datus.api.services.chat_task_manager import ChatTaskManager
from datus.api.services.history_pagination import get_history_content, get_history_page
from datus.models.history_archive import HistoryArchive, HistoryArchiveReadError
from datus.models.session_fork import ForkPoint, SessionNotReady, fork_session
from datus.models.session_manager import SessionManager, _open_sqlite
from datus.utils.result_pagination import SnapshotStore, list_page
from datus.utils.tool_archive import ToolArchive
from datus.utils.tool_result_store import ACTIVE_RESULT_STORE, ToolResultStore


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


@pytest.mark.asyncio
async def test_escaped_private_resources_survive_source_removal(tmp_path):
    root = tmp_path / "\u4ed3\u5e93"
    manager = SessionManager(session_dir=str(root))
    chat = manager.get_session("source")
    data = root / "source" / "data"
    marker = ToolArchive("test", "source", base_dir=data).archive("secret", 1, "output")
    dump = data / "history_1.jsonl"
    binary = data / "payload.raw"
    binary.write_bytes(b"\xff" + str(data).encode())
    payload = binary.read_bytes()
    user = {"role": "user", "content": f"Literal {marker}"}
    reply = {"role": "assistant", "content": marker}
    dump.write_text(json.dumps(user) + "\n" + json.dumps(reply) + "\n")
    dump.chmod(0o600)
    binary.chmod(0o400)

    await chat.add_items([user, reply])
    summary = f"Full session history (JSONL): {json.dumps(str(dump))}"
    await chat.replace_items([{"role": "assistant", "content": summary}])
    await chat.add_items([user, reply])
    manager.close_all_sessions()
    # Exercise escaped SQLite encoding as well as the nested JSON literal.
    with _open_sqlite(root / "source.db") as db:
        db.execute(
            "UPDATE agent_messages SET message_data=? WHERE id=(SELECT max(id) FROM agent_messages)",
            (json.dumps(reply),),
        )

    previous = os.umask(0o022)
    try:
        fork_session(manager, "source", "destination", "copy")
    finally:
        os.umask(previous)
    manager.delete_session("source")

    dest = root / "destination" / "data"
    copied = await manager.get_session("destination").get_items()
    restored = Path(json.loads(copied[0]["content"].split(": ", 1)[1]))
    assert restored == dest / dump.name
    assert copied[1] == user
    expected = marker.replace(str(data), str(dest))
    assert copied[2]["content"] == expected
    assert [json.loads(line) for line in restored.read_text().splitlines()] == [user, {**reply, "content": expected}]
    saved = next(dest.glob("*.txt"))
    assert saved.read_text() == "secret"
    assert (dest / binary.name).read_bytes() == payload
    assert (dest / binary.name).stat().st_mode & 0o777 == 0o400
    assert restored.stat().st_mode & 0o777 == 0o600
    assert saved.stat().st_mode & 0o777 == 0o600
    with _open_sqlite(root / "destination.db") as db:
        archive = HistoryArchive(db, root / "destination.db", "destination")
        messages = [json.loads(raw) for _, raw, _, _ in archive.archived_rows(1, archive.hidden_through)]
        assert messages == [user, {**reply, "content": expected}]
    manager.close_all_sessions()


@pytest.mark.asyncio
@pytest.mark.parametrize("competitor", ["database", "extra", "replacement"])
async def test_publication_conflict_removes_only_our_files(tmp_path, monkeypatch, competitor):
    manager = SessionManager(session_dir=str(tmp_path))
    await manager.get_session("source").add_items(turn(1))
    manager.close_all_sessions()
    data = tmp_path / "source" / "data"
    data.mkdir(parents=True)
    (data / "result").write_bytes(b"ours")
    resources = tmp_path / "destination"
    winner = resources / "data" / "winner"
    link = os.link

    def publish(source, target):
        if target != tmp_path / "destination.db":
            return link(source, target)

        assert (resources / "data" / "result").read_bytes() == b"ours"
        (tmp_path / "destination.db").write_bytes(b"competing database")
        if competitor == "replacement":
            resources.rename(tmp_path / "moved")
            winner.parent.mkdir(parents=True)
        if competitor != "database":
            winner.write_bytes(b"competing file")
        raise FileExistsError("another writer won")

    monkeypatch.setattr("datus.models.session_fork.os.link", publish)
    with pytest.raises(FileExistsError, match="another writer won"):
        fork_session(manager, "source", "destination", "copy")
    assert (tmp_path / "destination.db").read_bytes() == b"competing database"
    assert not (resources / "data" / "result").exists()
    if competitor == "database":
        assert not resources.exists()
    else:
        assert winner.read_bytes() == b"competing file"
    assert not list(tmp_path.glob(".fork-*"))


@pytest.mark.asyncio
async def test_relative_and_resolved_references_in_saved_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("sessions") / "\u4ed3\u5e93"
    manager = SessionManager(session_dir=str(root), scope="alice")
    source = root / "alice" / "source"
    data = source / "data"
    marker = ToolArchive("test", "source", base_dir=data).archive("private", 1, "output")
    result = next(data.glob("*.txt"))
    dump = data / "history_relative.jsonl"
    user = {"role": "user", "content": f"Do not change {marker}"}
    reply = {"role": "assistant", "content": marker}
    dump.write_text(json.dumps(user) + "\n" + json.dumps(reply) + "\n")

    session = manager.get_session("source")
    await session.add_items([user, reply])
    summary = f"Full session history (JSONL): {json.dumps(str(dump))}"
    await session.replace_items([{"role": "assistant", "content": summary}])
    await session.add_items(
        [user, {"role": "assistant", "content": marker.replace(str(result), str(result.resolve()))}]
    )
    manager.close_all_sessions()

    fork_session(manager, "source", "copy", "copy")
    manager.delete_session("source")
    manager = SessionManager(session_dir=str(root), scope="alice")
    dest = root / "alice" / "copy"
    copied = await manager.get_session("copy").get_items()
    restored = Path(json.loads(copied[0]["content"].split(": ", 1)[1]))
    saved = dest / "data" / result.name
    assert restored.resolve() == (dest / "data" / dump.name).resolve()
    assert copied[1] == user
    assert copied[2]["content"] == marker.replace(str(result), str(saved.resolve()))
    assert saved.read_text() == "private"
    with _open_sqlite(dest.with_suffix(".db")) as db:
        archive = HistoryArchive(db, dest.with_suffix(".db"), "copy")
        archived = [json.loads(raw) for _, raw, _, _ in archive.archived_rows(1, archive.hidden_through)]
    assert archived == [json.loads(line) for line in restored.read_text().splitlines()]
    assert archived[0] == user
    assert Path(archived[1]["content"].split("path=")[1].split(" preview=")[0]).resolve() == saved.resolve()
    manager.close_all_sessions()


@pytest.mark.asyncio
@pytest.mark.parametrize("relative", [False, True])
async def test_serialized_tool_paths_are_scoped_and_preserve_call_pairs(tmp_path, monkeypatch, relative):
    monkeypatch.chdir(tmp_path)
    root = (Path("sessions") if relative else tmp_path) / "\u4ed3\u5e93"
    manager = SessionManager(session_dir=str(root))
    data = root / "source" / "data"
    data.mkdir(parents=True)
    result = data / "\u5f52\u6863.txt"
    result.write_text("stored bytes")
    child = SessionManager(session_dir=str(data.parent))
    nested = data.parent / "nested" / "data"
    nested.mkdir(parents=True)
    (nested / "child.txt").write_text("child bytes")
    await child.get_session("nested").add_items(
        [{"role": "user", "content": str(nested)}, {"role": "assistant", "content": str(nested)}]
    )
    child.close_all_sessions()
    args = {
        "path": str(result),
        "paths": [str(data), str(data) + "/", str(nested), str(nested.resolve()) + "/"],
        "offset": 2,
        "text": str(result),
        "query": str(data),
    }
    arguments = json.dumps(args)
    assert "\\u" in arguments

    def turn_with_call(call_id, raw):
        return [
            {"role": "user", "content": arguments},
            {"type": "function_call", "call_id": call_id, "name": "read_file", "arguments": raw},
            {"type": "function_call_output", "call_id": call_id, "output": "stored bytes"},
            {"role": "assistant", "content": arguments},
        ]

    original = turn_with_call("archived", arguments)
    dump = data / "history_call.jsonl"
    dump.write_text("".join(json.dumps(item) + "\n" for item in original))
    session = manager.get_session("source")
    await session.add_items(original)
    await session.replace_items([{"role": "assistant", "content": "summary"}])
    await session.add_items(turn_with_call("current", arguments))
    unrelated = [
        json.dumps({"path": str(root / "source2" / "data")}),
        json.dumps({"path": str(data.parent / "unmanaged" / "data")}),
        json.dumps({"path": str(data.parent / "database")}),
        json.dumps({"path": str(root / "source2" / "data" / result.name)}),
        json.dumps({"path": str(data / ".." / "outside")}),
        json.dumps({"path": str(root / "source" / ".." / "other" / "data" / result.name)}),
        json.dumps({"path": str(root / "source" / "unmanaged" / "data" / result.name)}),
        json.dumps({"text": str(result), "query": f"read {result}"}),
        '{"archive_path": "' + str(result) + '"',
        "plain text",
        json.dumps([str(result)]),
    ]
    for index, raw in enumerate(unrelated):
        await session.add_items(turn_with_call(str(index), raw))
    manager.close_all_sessions()
    fork_session(manager, "source", "copy", "copy")
    manager.delete_session("source")

    manager = SessionManager(session_dir=str(root))
    dest = root / "copy"
    live = await manager.get_session("copy").get_items()
    with _open_sqlite(dest.with_suffix(".db")) as db:
        archive = HistoryArchive(db, dest.with_suffix(".db"), "copy")
        archived = [json.loads(raw) for _, raw, _, _ in archive.archived_rows(1, archive.hidden_through)]
    assert archived == [json.loads(line) for line in (dest / "data" / dump.name).read_text().splitlines()]
    for call_id, items in (("archived", archived), ("current", live[1:5])):
        prompt, call, output, answer = items
        assert call["call_id"] == output["call_id"] == call_id
        assert prompt["content"] == answer["content"] == arguments
        updated = json.loads(call["arguments"])
        parent_dir = dest.resolve() / "data"
        child_dir = dest.resolve() / "nested" / "data"
        assert updated == {
            **args,
            "path": str(parent_dir / result.name),
            "paths": [str(parent_dir), str(parent_dir) + "/", str(child_dir), str(child_dir) + "/"],
        }
        for directory in updated["paths"]:
            assert Path(directory).is_dir()
        assert (Path(updated["paths"][-1]) / "child.txt").read_text() == "child bytes"
        assert Path(updated["path"]).read_text() == "stored bytes"
    assert [item["arguments"] for item in live[5:] if item.get("type") == "function_call"] == unrelated
    child = SessionManager(session_dir=str(dest))
    prompt, reply = await child.get_session("nested").get_items()
    assert prompt["content"] == str(nested)
    assert reply["content"] == str(dest.resolve() / "nested" / "data")
    child.close_all_sessions()
    manager.close_all_sessions()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_assets", [True, False])
async def test_competing_empty_directory_survives_publication(tmp_path, monkeypatch, with_assets):
    import datus.models.session_fork as module

    manager = SessionManager(session_dir=str(tmp_path))
    await manager.get_session("source").add_items(turn(1))
    manager.close_all_sessions()
    if with_assets:
        data = tmp_path / "source" / "data"
        data.mkdir(parents=True)
        (data / "item").write_text("private")

    resources = tmp_path / "copy"
    stage = module._copy_database
    winner = None

    def race(*args):
        nonlocal winner
        stage(*args)
        resources.mkdir()
        winner = resources.stat()

    monkeypatch.setattr(module, "_copy_database", race)
    with pytest.raises(FileExistsError):
        fork_session(manager, "source", "copy", "copy")
    assert os.path.samestat(winner, resources.stat())
    assert not list(resources.iterdir())
    assert not (tmp_path / "copy.db").exists()
    assert not list(tmp_path.glob(".fork-*"))


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="POSIX creation mode and umask")
@pytest.mark.parametrize("parent_mode", [0o400, 0o600], ids=["parent-0400", "parent-0600"])
@pytest.mark.parametrize("child_mode", [0o400, 0o600], ids=["child-0400", "child-0600"])
async def test_private_databases_stay_private_from_first_open(tmp_path, monkeypatch, parent_mode, child_mode):
    manager = SessionManager(session_dir=str(tmp_path))
    child = SessionManager(session_dir=str(tmp_path / "source"))
    await manager.get_session("source").add_items(turn(1))
    await child.get_session("nested").add_items(turn(2))
    child.close_all_sessions()
    manager.close_all_sessions()

    sources = {tmp_path / "source.db": parent_mode, tmp_path / "source" / "nested.db": child_mode}
    for source, mode in sources.items():
        source.chmod(mode)
    original = {source: source.read_bytes() for source in sources}

    opened = {}

    @contextmanager
    def observe(path):
        opened[path.name] = path.stat().st_mode & 0o777
        with _open_sqlite(path) as db:
            yield db

    monkeypatch.setattr("datus.models.session_fork._open_sqlite", observe)
    previous = os.umask(0o022)
    try:
        fork_session(manager, "source", "copy", "copy")
    finally:
        os.umask(previous)

    copies = [tmp_path / "copy.db", tmp_path / "copy" / "nested.db"]
    published = {path.name: path.stat().st_mode & 0o777 for path in copies}
    for source, mode in sources.items():
        assert source.stat().st_mode & 0o777 == mode
        assert source.read_bytes() == original[source]

    assert opened == published == {"copy.db": 0o600, "nested.db": 0o600}

    manager.delete_session("source")
    for index, path in enumerate(copies, start=1):
        reopened = SessionManager(session_dir=str(path.parent))
        session = reopened.get_session(path.stem)
        assert await session.get_items() == turn(index)
        await session.add_items(turn(3))
        reopened.close_all_sessions()
        assert await reopened.get_session(path.stem).get_items() == turn(index) + turn(3)
        reopened.close_all_sessions()


@pytest.mark.asyncio
async def test_mid_publication_collision_preserves_competing_file(tmp_path, monkeypatch):
    manager = SessionManager(session_dir=str(tmp_path))
    await manager.get_session("source").add_items(turn(1))
    manager.close_all_sessions()
    data = tmp_path / "source" / "data"
    data.mkdir(parents=True)
    for name in ("a", "b"):
        (data / name).write_text("ours")

    link = os.link
    attempts = []

    def race(source, target):
        assert not (tmp_path / "copy.db").exists()
        attempts.append(target)
        if len(attempts) == 2:
            target.write_text("winner")
        link(source, target)

    monkeypatch.setattr("datus.models.session_fork.os.link", race)
    with pytest.raises(FileExistsError):
        fork_session(manager, "source", "copy", "copy")
    first, winner = attempts
    assert not first.exists()
    assert winner.read_text() == "winner"
    assert manager.list_sessions() == ["source"]
    assert not list(tmp_path.glob(".fork-*"))


@pytest.mark.asyncio
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("blocks", [False, True])
@pytest.mark.parametrize("archived", [False, True])
async def test_turn_fork_preserves_only_referenced_pagination_snapshots(tmp_path, compact, blocks, archived):
    manager = SessionManager(session_dir=str(tmp_path))
    root = Path(manager.session_dir)
    session = manager.get_session("source")
    scope = {"policy": "sales"}
    rows = ["orders", "products"]
    token = ACTIVE_RESULT_STORE.set(ToolResultStore(SimpleNamespace(dir=root / "source" / "data")))
    try:
        store = SnapshotStore()
        kept = store.save("list_tables", rows, scope, {})
        later = store.save("list_tables", ["future"], scope, {})
        first = list_page(rows, kept, 1, 0)
        output = json.dumps({"success": 1, "result": first})
        if archived:
            archive = ToolArchive("test", "source", base_dir=root / "source" / "data")
            output = archive.archive(output, 1, "output")
        call = {"type": "function_call", "name": "list_tables", "call_id": "a", "arguments": "{}"}
        result = {"type": "function_call_output", "call_id": "a", "output": output}
        if blocks:
            call = {
                "role": "assistant",
                "content": [{"type": "tool_use", "name": "list_tables", "id": "a", "input": {}}],
            }
            content = [{"type": "text", "text": output}]
            result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": content}]}

        await session.add_items(
            [
                turn(1)[0],
                call,
                result,
                turn(1)[1],
                turn(2)[0],
                {"type": "function_call", "name": "list_tables", "call_id": "b", "arguments": "{}"},
                {
                    "type": "function_call_output",
                    "call_id": "b",
                    "output": {"result": list_page(["future"], later, 1, 0)},
                },
                turn(2)[1],
            ]
        )
        if compact:
            await session.replace_items([{"role": "assistant", "content": "summary"}])

        point = ForkPoint(1, str(uuid.uuid5(uuid.NAMESPACE_URL, "source:1")))
        fork_session(manager, "source", "copy", "copy", fork_point=point)
        manager.close_all_sessions()
        manager.delete_session("source")
        ACTIVE_RESULT_STORE.set(ToolResultStore(SimpleNamespace(dir=root / "copy" / "data")))
        copied = SnapshotStore()
        restored = copied.read(kept, "list_tables", scope, {})
        assert list_page(restored, kept, 1, first["extra"]["next_offset"])["items"] == ["products"]
        with pytest.raises(ValueError, match="unavailable"):
            copied.read(later, "list_tables", scope, {})
        with pytest.raises(ValueError, match="unavailable"):
            copied.read(kept, "list_schemas", scope, {})
        with pytest.raises(ValueError, match="unavailable"):
            copied.read(kept, "list_tables", {"policy": "other"}, {})
    finally:
        ACTIVE_RESULT_STORE.reset(token)


@pytest.mark.asyncio
async def test_turn_fork_keeps_legacy_result_and_only_retained_dump_rows(tmp_path):
    manager = SessionManager(session_dir=str(tmp_path))
    session = manager.get_session("source")
    data = tmp_path / "source" / "data"
    store = ToolResultStore(ToolArchive("test", "source", base_dir=data))
    store.root.mkdir()
    wire = json.dumps({"items": ["kept"]})
    rid = hashlib.sha256(wire.encode()).hexdigest()
    (store.root / f"{rid}.json").write_text(json.dumps({"sha256": rid}))
    (store.root / f"{rid}.raw").write_text(wire)
    legacy = {"result": {"extra": {"read_with": "read_tool_result", "result_id": rid}}}
    await session.add_items(
        [
            turn(1)[0],
            {"type": "function_call", "call_id": "a", "name": "lookup", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "a", "output": legacy},
            turn(1)[1],
        ]
    )
    first = await session.get_items()
    dump = data / "history_kept.jsonl"
    dump.write_text("".join(json.dumps(row) + "\n" for row in first + turn(3)))
    (data / "history_other.jsonl").write_text(json.dumps(turn(3)[0]))
    await session.add_items(
        [
            turn(2)[0],
            {
                "type": "function_call",
                "call_id": "b",
                "name": "read_file",
                "arguments": json.dumps({"path": str(dump)}),
            },
            {"type": "function_call_output", "call_id": "b", "output": "kept"},
            turn(2)[1],
            *turn(3),
        ]
    )
    point = ForkPoint(2, str(uuid.uuid5(uuid.NAMESPACE_URL, "source:5")))
    fork_session(manager, "source", "copy", "copy", fork_point=point)
    manager.close_all_sessions()
    manager.delete_session("source")

    copied = tmp_path / "copy" / "data"
    assert [json.loads(line) for line in (copied / dump.name).read_text().splitlines()] == first
    assert not (copied / "history_other.jsonl").exists()
    restored = ToolResultStore(SimpleNamespace(dir=copied)).recover_legacy(legacy)
    assert json.loads(Path(restored["result"]["archive_path"]).read_text())["text"] == wire


@pytest.mark.asyncio
@pytest.mark.parametrize("rejected", [False, True])
async def test_child_fork_counts_runs_not_inserts_or_rejected_resumes(tmp_path, rejected):
    manager = SessionManager(session_dir=str(tmp_path))
    child = SessionManager(session_dir=str(tmp_path / "source"))
    run = turn(1)
    if not rejected:
        run[1:1] = [
            {"type": "function_call", "call_id": "t", "name": "lookup", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "t", "output": "ok"},
            {"role": "user", "content": [{"type": "text", "text": "also include totals"}]},
        ]
    await child.get_session("nested").add_items(run + turn(2))
    child.close_all_sessions()
    calls = [
        {"type": "function_call", "name": "task", "call_id": "a", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "a", "output": {"success": 1, "result": {"session_id": "nested"}}},
    ]
    if rejected:
        failure = {"session_id": "nested", "blocker_code": "table_target_unverified"}
        calls.extend(
            [
                {"type": "function_call", "name": "task", "call_id": "b", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "b", "output": {"success": 0, "result": failure}},
            ]
        )
    await manager.get_session("source").add_items([turn(1)[0], *calls, turn(1)[1], *turn(2)])
    point = ForkPoint(1, str(uuid.uuid5(uuid.NAMESPACE_URL, "source:1")))
    fork_session(manager, "source", "copy", "copy", fork_point=point)
    manager.close_all_sessions()

    copied = SessionManager(session_dir=str(tmp_path / "copy"))
    assert await copied.get_session("nested").get_items() == run
    copied.close_all_sessions()


@pytest.mark.asyncio
@pytest.mark.parametrize("compact", [False, True])
async def test_fork_at_history_prompt_keeps_only_complete_runs(tmp_path, compact):
    service = ChatService(
        SimpleNamespace(session_dir=str(tmp_path), datasource_configs={}), task_manager=ChatTaskManager()
    )
    manager = SessionManager(session_dir=str(tmp_path), scope="alice")
    root = Path(manager.session_dir)
    sid, tid = "chat_session_source", "chat_session_copy"
    session = manager.get_session(sid)
    child = SessionManager(session_dir=str(root / sid))
    tools = ToolArchive("test", sid, base_dir=root / sid / "data")
    kept = []

    for n in (1, 2):
        await child.get_session("nested").add_items(turn(n))
        marker = tools.archive(f"output {n}", n, "output")
        messages = [
            turn(n)[0],
            {"role": "assistant", "content": "checking"},
            {"type": "function_call", "name": "task", "call_id": "a", "arguments": "{}"},
            {
                "type": "function_call_output",
                "call_id": "a",
                "output": json.dumps({"result": {"session_id": "nested"}}),
            },
            {"role": "assistant", "content": [{"type": "tool_use", "name": "lookup", "id": "b", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "b", "content": marker}]},
            turn(n)[1],
        ]
        await session.add_items(messages)
        manager.save_session_meta(sid, f"execution_context.turn.{n}", json.dumps({"datasource": f"db{n}"}))
        manager.save_user_message_context(sid, {"table_paths": [f"table{n}"]})
        if n == 1:
            kept = messages
    await child.get_session("unrelated").add_items(turn(3))
    child.close_all_sessions()
    manager.save_session_meta(sid, "execution_context", json.dumps({"datasource": "future"}))
    if compact:
        await session.replace_items([{"role": "assistant", "content": "summary knows answer 2"}])
        await session.add_items(turn(3))
        await session.replace_items([{"role": "assistant", "content": "summary knows answer 3"}])

    page = get_history_page(service, sid, "alice", 1, None, turn=1)
    first = page.turns[0]
    point = ForkPoint(first.index, first.message_id)
    fork_session(manager, sid, tid, "kept", fork_point=point)
    manager.close_all_sessions()
    manager.delete_session(sid)
    copied = manager.get_session(tid)
    assert await copied.get_items() == json.loads(json.dumps(kept).replace(sid, tid))
    assert [p.read_text() for p in (root / tid / "data").glob("*.txt")] == ["output 1"]
    nested = SessionManager(session_dir=str(root / tid))
    assert nested.list_sessions() == ["nested"]
    assert await nested.get_session("nested").get_items() == turn(1)
    nested.close_all_sessions()
    assert manager.load_session_meta(tid, "execution_context.turn.2") is None
    restored = get_history_page(service, tid, "alice", 10, None)
    assert restored.total_turns == 1
    assert restored.execution_context["datasource"] == "db1"
    assert restored.messages[0].at_context.table_paths == ["table1"]
    await copied.add_items(turn(4))
    await copied.replace_items([{"role": "assistant", "content": "new summary"}])
    assert [t.text for t in get_history_page(service, tid, "alice", 10, None).turns] == ["question 1", "question 4"]
    manager.close_all_sessions()


@pytest.mark.asyncio
async def test_edit_fork_excludes_prompt_and_rejects_stale_or_open_turns(tmp_path):
    manager = SessionManager(session_dir=str(tmp_path))
    session = manager.get_session("chat")
    await session.add_items(
        turn(1) + [turn(2)[0], {"type": "function_call", "name": "lookup", "call_id": "open"}, turn(2)[1]]
    )
    first, second = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"chat:{i}")) for i in (1, 3)]
    for point in [ForkPoint(2, first), ForkPoint(3, second), ForkPoint(2, second), ForkPoint(0, first)]:
        with pytest.raises(SessionNotReady):
            fork_session(manager, "chat", "invalid", "copy", fork_point=point)
    assert not manager.session_exists("invalid")
    fork_session(manager, "chat", "earlier", "edit", fork_point=ForkPoint(2, second, True))
    assert await manager.get_session("earlier").get_items() == turn(1)
    fork_session(manager, "chat", "empty", "edit", fork_point=ForkPoint(1, first, True))
    assert not manager.get_session_info("empty").get("first_user_message")
    assert await manager.get_session("empty").get_items() == []
    await manager.get_session("empty").add_items(turn(9))
    assert manager.get_session_info("empty")["first_user_message"] == "question 9"
    manager.close_all_sessions()
