# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Unit tests for datus/models/session_manager.py.

Tests cover:
- SessionManager.__init__: session_dir creation
- SessionManager._validate_session_id: regex validation
- SessionManager.get_session / create_session: session creation and caching
- SessionManager.clear_session: clearing conversation history
- SessionManager.delete_session: session deletion with DB file removal
- SessionManager.rewind_session: conversation rewinding with turn filtering
- SessionManager.list_sessions: listing sessions with limit and sort
- SessionManager.session_exists: existence check against SQLite data
- SessionManager.get_session_info: detailed session info retrieval
- SessionManager.close_all_sessions: cache cleanup
- SessionManager.save/load_context_state: durable occupancy measurement

NO MOCK EXCEPT LLM. All objects are real backed by real SQLite in tmp_path.
"""

import asyncio
import gc
import json
import os
import sqlite3
import threading
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from agents.extensions.memory import AdvancedSQLiteSession

from datus.models.session_manager import (
    SessionManager,
    close_in_worker_thread,
    extract_agent_from_session_id,
    session_matches_agent,
)
from datus.models.sqlite_session import SESSION_CONTEXT_USED_KEY
from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus
from datus.storage.session_state import ContextState
from datus.utils.async_utils import run_async
from datus.utils.exceptions import DatusException
from datus.utils.path_manager import DatusPathManager


def _tool_content(call_id, duration, parent=None):
    return {
        "tool_call_id": call_id,
        "parent_action_id": parent,
        "parts": [
            {
                "type": "call-tool-result",
                "payload": {
                    "callToolId": call_id,
                    "toolName": "execute_sql",
                    "duration": duration,
                    "shortDesc": "Done",
                    "result": {"success": 1, "result": {"rows": 1}},
                },
            }
        ],
    }


@pytest.mark.asyncio
async def test_tool_contents_follow_rewind_rollback_clear_and_compaction(tmp_path):
    manager = SessionManager(session_dir=str(tmp_path))
    session_id = "chat_session_content_lifecycle"
    session = manager.get_session(session_id)
    for call_id, duration in [("first", 0.329), ("second", 2.5)]:
        previous = manager.get_max_message_id(session_id)
        await session.add_items(
            [
                {"role": "user", "content": call_id},
                {"type": "function_call", "call_id": call_id, "name": "execute_sql", "arguments": "{}"},
                {"type": "function_call_output", "call_id": call_id, "output": "{}"},
            ]
        )
        manager.save_message_contents(session_id, {call_id: _tool_content(call_id, duration)}, previous)
    rewound = manager.rewind_session(session_id, 1)
    assert set(manager.get_tool_result_contents(rewound)) == {"first"}
    assert manager.get_tool_result_contents(rewound)["first"]["duration"] == 0.329
    checkpoint = manager.checkpoint_turn(session_id)
    await session.add_items([{"type": "function_call_output", "call_id": "third", "output": "{}"}])
    manager.save_message_contents(session_id, {"third": _tool_content("third", 1.25)}, checkpoint.max_message_id)
    manager.rollback_turn(session_id, checkpoint)
    assert set(manager.get_tool_result_contents(session_id)) == {"first", "second"}
    await session.replace_items([{"role": "user", "content": "compacted"}])
    assert set(manager.get_tool_result_contents(session_id)) == {"first", "second"}
    manager.clear_session(rewound)
    assert manager.get_tool_result_contents(rewound) == {}


@pytest.mark.asyncio
async def test_nested_tool_contents_are_stored_with_the_outer_task_message(tmp_path):
    manager = SessionManager(session_dir=str(tmp_path))
    session_id = "chat_session_nested_contents"
    session = manager.get_session(session_id)
    await session.add_items(
        [
            {"role": "user", "content": "Run task"},
            {"type": "function_call", "call_id": "outer", "name": "task", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "outer", "output": "{}"},
        ]
    )
    records = {
        "leaf": _tool_content("leaf", 0.125, "inner"),
        "inner": _tool_content("inner", 1.5, "middle"),
        "middle": _tool_content("middle", 2.5, "outer"),
        "outer": _tool_content("outer", 3.5),
        "orphan": _tool_content("orphan", 99),
        "cycle": _tool_content("cycle", 1, "cycle"),
    }
    manager.save_message_contents(session_id, records)
    results = manager.get_tool_result_contents(session_id)
    assert results == {key: records[key]["parts"][0]["payload"] for key in ["leaf", "inner", "middle", "outer"]}
    copied = manager.copy_session(session_id, "copied")
    assert manager.get_tool_result_contents(copied) == results


@pytest.mark.asyncio
async def test_multiple_native_tool_contents_stay_out_of_user_messages(tmp_path):
    manager = SessionManager(session_dir=str(tmp_path))
    assert manager.get_tool_result_contents("missing_session") == {}
    manager.save_message_contents("missing_session", {})
    session_id = "chat_session_native_contents"
    session = manager.get_session(session_id)
    assert manager.get_tool_result_contents(session_id) == {}
    items = [
        {"role": "user", "content": "question"},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": call_id, "content": "{}"} for call_id in ["a", "b"]],
        },
    ]
    await session.add_items(items)
    records = {
        "user": {"text": "question", "parts": [{"type": "markdown", "payload": {"content": "Original question"}}]},
        "a": _tool_content("a", 0.125),
        "b": _tool_content("b", 2.5),
    }
    manager.save_message_contents(session_id, records)
    history = manager.get_session_messages(session_id)
    assert history[0]["message_contents"] == records["user"]["parts"]
    assert manager.get_tool_result_contents(session_id) == {
        key: records[key]["parts"][0]["payload"] for key in ["a", "b"]
    }
    assert await session.get_items() == items
    manager.save_message_contents(session_id, records)
    with sqlite3.connect(os.path.join(manager.session_dir, f"{session_id}.db")) as conn:
        saved = manager._read_message_contents(conn, session_id)
    assert sorted(len(parts) for parts in saved.values()) == [1, 2]


@pytest.mark.asyncio
async def test_tool_contents_do_not_attach_to_previous_turns(tmp_path):
    manager = SessionManager(session_dir=str(tmp_path))
    session_id = "chat_session_old_contents"
    session = manager.get_session(session_id)
    await session.add_items([{"type": "function_call_output", "call_id": "same_id", "output": "{}"}])
    boundary = manager.get_max_message_id(session_id)
    manager.save_message_contents(session_id, {"same_id": _tool_content("same_id", 5)}, boundary)
    assert manager.get_tool_result_contents(session_id) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw",
    [
        "{",
        "null",
        "42",
        '"text"',
        "{}",
        '[null,42,"text",[]]',
        '[{"type":"call-tool-result"}]',
        '[{"type":"call-tool-result","payload":null}]',
        '[{"type":"call-tool-result","payload":[]}]',
        '[{"type":"call-tool-result","payload":{"callToolId":[]}}]',
        '[{"type":"call-tool-result","payload":{"callToolId":{}}}]',
        '[{"type":"call-tool-result","payload":{"callToolId":42}}]',
    ],
)
async def test_corrupt_tool_content_rows_do_not_hide_valid_results(tmp_path, raw):
    manager = SessionManager(session_dir=str(tmp_path))
    session_id = "chat_session_corrupt_contents"
    session = manager.get_session(session_id)
    await session.add_items(
        [
            {"type": "function_call_output", "call_id": "valid", "output": "{}"},
            {"type": "function_call_output", "call_id": "corrupt", "output": "{}"},
        ]
    )
    record = _tool_content("valid", 0.329)
    manager.save_message_contents(session_id, {"valid": record})
    with sqlite3.connect(os.path.join(manager.session_dir, f"{session_id}.db")) as conn:
        message_id = conn.execute("SELECT MAX(id) FROM agent_messages WHERE session_id = ?", (session_id,)).fetchone()[
            0
        ]
        conn.execute("INSERT INTO chat_message_contents VALUES (?, ?, ?)", (session_id, message_id, raw))
    assert manager.get_tool_result_contents(session_id) == {"valid": record["parts"][0]["payload"]}


@pytest.mark.asyncio
async def test_mixed_tool_content_parts_preserve_valid_payloads(tmp_path):
    manager = SessionManager(session_dir=str(tmp_path))
    session_id = "chat_session_mixed_contents"
    await manager.get_session(session_id).add_items(
        [{"type": "function_call_output", "call_id": "valid", "output": "{}"}]
    )
    record = _tool_content("valid", 0.329)
    record["parts"] = [
        None,
        42,
        [],
        {"type": "call-tool-result", "payload": None},
        *record["parts"],
        {"type": "call-tool-result", "payload": {"callToolId": ""}},
        {"type": "markdown", "payload": {"callToolId": "ignored"}},
    ]
    manager.save_message_contents(session_id, {"valid": record})
    assert manager.get_tool_result_contents(session_id) == {
        "valid": _tool_content("valid", 0.329)["parts"][0]["payload"]
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _insert_messages(session_dir, session_id, messages):
    """Insert messages directly into a session's SQLite database.

    Each message is a dict with at least 'role' and 'content'.
    An optional 'created_at' key controls the timestamp.
    """
    db_path = os.path.join(session_dir, f"{session_id}.db")
    with sqlite3.connect(db_path) as conn:
        for idx, msg in enumerate(messages):
            created_at = msg.pop("created_at", f"2025-01-01T00:00:{idx:02d}")
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                (session_id, json.dumps(msg), created_at),
            )
        conn.commit()


def _count_messages(session_dir, session_id):
    """Count messages in a session's SQLite database."""
    db_path = os.path.join(session_dir, f"{session_id}.db")
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "SELECT COUNT(*) FROM agent_messages WHERE session_id = ?",
            (session_id,),
        )
        return cursor.fetchone()[0]


def _read_messages(session_dir, session_id):
    """Read all messages from a session's SQLite database as parsed dicts."""
    db_path = os.path.join(session_dir, f"{session_id}.db")
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "SELECT message_data FROM agent_messages WHERE session_id = ? ORDER BY created_at",
            (session_id,),
        )
        rows = cursor.fetchall()
    return [json.loads(row[0]) for row in rows]


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


def _open_connections_from_worker_threads(session, count: int = 8) -> list:
    """Write through the SDK from several worker threads and return the connections it opened."""

    async def write():
        await asyncio.gather(*(session.add_items([{"role": "user", "content": f"m{i}"}]) for i in range(count)))

    run_async(write())
    connections = list(session._connections)
    assert connections
    return connections


@pytest.mark.asyncio
async def test_close_in_worker_thread_runs_a_queued_close_after_repeated_cancellation(monkeypatch):
    """A close still queued for a worker thread runs even if the caller is cancelled twice."""
    release = asyncio.Event()
    ran = []

    async def queued_to_thread(func):
        await release.wait()  # the executor is busy; this close waits its turn
        return func()

    monkeypatch.setattr(asyncio, "to_thread", queued_to_thread)
    waiter = asyncio.create_task(close_in_worker_thread(lambda: ran.append("closed")))
    await asyncio.sleep(0)
    waiter.cancel()
    await asyncio.sleep(0)
    waiter.cancel()
    await asyncio.sleep(0)
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert ran == ["closed"]


@pytest.fixture
def sm(real_agent_config):
    """Create a SessionManager backed by real PathManager from real_agent_config."""
    manager = SessionManager()
    yield manager
    manager.close_all_sessions()


@pytest.fixture
def sm_custom(tmp_path):
    """Create a SessionManager with a custom session_dir (SaaS-style per-project isolation)."""
    custom_dir = str(tmp_path / "project_sessions")
    manager = SessionManager(session_dir=custom_dir)
    yield manager
    manager.close_all_sessions()


@contextmanager
def _track_sqlite_connections(monkeypatch, *, trace=None):
    connect = sqlite3.connect
    open_connections = set()

    class TrackingConnection(sqlite3.Connection):
        def close(self) -> None:
            super().close()
            open_connections.remove(self)

    def tracked_connect(*args, **kwargs):
        conn = connect(*args, **kwargs, factory=TrackingConnection)
        open_connections.add(conn)
        if trace is not None:
            conn.set_trace_callback(trace)
        return conn

    gc_was_enabled = gc.isenabled()
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", tracked_connect)
        gc.disable()
        try:
            yield open_connections
        finally:
            for conn in open_connections.copy():
                conn.close()
            if gc_was_enabled:
                gc.enable()


@pytest.mark.parametrize(
    "read,expected",
    [
        pytest.param(lambda sm, sid: sm.get_session_info(sid)["message_count"], 2, id="get_session_info"),
        pytest.param(lambda sm, sid: sm.session_exists(sid), True, id="session_exists_early_return"),
        pytest.param(lambda sm, sid: sm.get_session_messages(sid)[0]["content"], "Question", id="get_session_messages"),
        pytest.param(
            lambda sm, sid: sm.get_tool_result_contents(sid)["call"]["duration"], 1.25, id="_get_tool_display_contents"
        ),
        pytest.param(lambda sm, sid: sm.load_session_meta(sid, "key"), "value", id="load_session_meta"),
    ],
)
def test_session_reads_close_sqlite_immediately(sm_custom, monkeypatch, read, expected):
    session_id = "session_close"
    session = sm_custom.get_session(session_id)
    run_async(
        session.add_items(
            [
                {"role": "user", "content": "Question"},
                {"type": "function_call_output", "call_id": "call", "output": "{}"},
            ]
        )
    )
    sm_custom.save_message_contents(session_id, {"call": _tool_content("call", 1.25)})
    sm_custom.save_session_meta(session_id, "key", "value")

    with _track_sqlite_connections(monkeypatch) as open_connections:
        assert read(sm_custom, session_id) == expected
        assert len(open_connections) == 0


@pytest.mark.parametrize(
    "value,expected,transaction_end",
    [pytest.param("new", "new", "COMMIT", id="commit"), pytest.param("reject", "old", "ROLLBACK", id="rollback")],
)
def test_session_metadata_write_closes_sqlite_after_transaction(
    sm_custom, monkeypatch, value, expected, transaction_end
):
    session_id = "metadata_close"
    sm_custom.get_session(session_id)
    sm_custom.save_session_meta(session_id, "key", "old")
    db_path = Path(sm_custom.session_dir) / f"{session_id}.db"
    with closing(sqlite3.connect(db_path)) as conn, conn:
        # FAIL leaves the update pending, so the transaction must undo it.
        conn.execute(
            "CREATE TRIGGER reject_metadata AFTER UPDATE ON session_meta WHEN NEW.value = 'reject' "
            "BEGIN SELECT RAISE(FAIL, 'metadata rejected'); END"
        )

    statements = []
    with _track_sqlite_connections(monkeypatch, trace=statements.append) as open_connections:
        sm_custom.save_session_meta(session_id, "key", value)
        assert transaction_end in statements
        assert len(open_connections) == 0
    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute("SELECT value FROM session_meta WHERE session_id = ? AND key = ?", (session_id, "key"))
        assert row.fetchone() == (expected,)


# ===========================================================================
# TestSessionManagerInit
# ===========================================================================


class TestSessionManagerInit:
    """Tests for SessionManager.__init__."""

    def test_init_creates_session_dir(self, sm):
        """SessionManager creates the session directory on init.

        After the project-aware refactor the default sessions root is
        ``{home}/sessions/{project_name}``; assert on the prefix (``sessions``
        followed by a separator) instead of a strict ``endswith``.
        """
        assert os.path.isdir(sm.session_dir)
        assert os.path.basename(os.path.dirname(sm.session_dir)) == "sessions"

    def test_init_sessions_cache_is_empty(self, sm):
        """SessionManager starts with an empty session cache."""
        assert isinstance(sm._sessions, dict)
        assert len(sm._sessions) == 0

    def test_init_session_dir_is_string(self, sm):
        """session_dir is stored as a plain string, not a Path object."""
        assert isinstance(sm.session_dir, str)
        assert os.path.isabs(sm.session_dir)

    def test_init_idempotent_directory_creation(self, sm):
        """Calling __init__ again does not fail even if the directory exists."""
        sm2 = SessionManager()
        assert os.path.isdir(sm2.session_dir)
        assert sm2.session_dir == sm.session_dir


# ===========================================================================
# TestValidateSessionId
# ===========================================================================


class TestValidateSessionId:
    """Tests for SessionManager._validate_session_id static method."""

    def test_validate_simple_alphanumeric(self):
        """Alphanumeric session IDs are accepted."""
        result = SessionManager._validate_session_id("abc123")
        assert result == "abc123"

    def test_validate_with_hyphens_and_underscores(self):
        """Session IDs with hyphens and underscores are accepted."""
        result = SessionManager._validate_session_id("my-session_01")
        assert result == "my-session_01"

    def test_validate_rejects_spaces(self):
        """Session IDs containing spaces are rejected."""
        with pytest.raises(ValueError, match="Invalid session ID"):
            SessionManager._validate_session_id("bad session")

    def test_validate_accepts_dots(self):
        """Session IDs containing dots are accepted."""
        result = SessionManager._validate_session_id("session.1")
        assert result == "session.1"

    def test_validate_rejects_slashes(self):
        """Session IDs with path separators are rejected to prevent path traversal."""
        with pytest.raises(ValueError, match="Invalid session ID"):
            SessionManager._validate_session_id("../etc/passwd")

    def test_validate_rejects_empty_string(self):
        """Empty session IDs are rejected."""
        with pytest.raises(ValueError, match="Invalid session ID"):
            SessionManager._validate_session_id("")

    def test_validate_rejects_special_characters(self):
        """Session IDs with special characters like @ # $ are rejected."""
        for char in ["@", "#", "$", "!", "~", " ", "/"]:
            with pytest.raises(ValueError):
                SessionManager._validate_session_id(f"bad{char}id")


# ===========================================================================
# TestSessionManagerExecution
# ===========================================================================


class TestSessionManagerExecution:
    """Tests for core session operations: get, create, clear, delete, list, exists, info."""

    # -- get_session / create_session --

    def test_get_session_returns_advanced_sqlite_session(self, sm):
        """get_session returns an AdvancedSQLiteSession instance."""
        session = sm.get_session("test-session-1")
        assert isinstance(session, AdvancedSQLiteSession)
        assert session.session_id == "test-session-1"

    def test_get_session_creates_db_file(self, sm):
        """get_session creates a .db file in the session directory."""
        sm.get_session("db-file-check")
        db_path = os.path.join(sm.session_dir, "db-file-check.db")
        assert os.path.isfile(db_path)

    def test_get_session_caches_session(self, sm):
        """get_session returns the same object on subsequent calls."""
        session1 = sm.get_session("cached-session")
        session2 = sm.get_session("cached-session")
        assert session1 is session2
        assert len(sm._sessions) == 1

    def test_get_session_invalid_id_raises(self, sm):
        """get_session raises ValueError for invalid session IDs."""
        with pytest.raises(ValueError, match="Invalid session ID"):
            sm.get_session("bad session!")

    def test_create_session_is_alias_for_get_session(self, sm):
        """create_session returns the same session object as get_session."""
        session_via_create = sm.create_session("alias-test")
        session_via_get = sm.get_session("alias-test")
        assert session_via_create is session_via_get

    def test_rollback_turn_removes_messages_structure_and_usage_after_checkpoint(self, sm):
        import asyncio

        session_id = "rollback-unanswered"
        session = sm.get_session(session_id)
        asyncio.run(
            session.add_items(
                [
                    {"role": "user", "content": "kept question"},
                    {"role": "assistant", "content": "kept answer"},
                ]
            )
        )
        checkpoint = sm.checkpoint_turn(session_id)

        sm.save_message_contents(
            session_id,
            {"kept": {"text": "kept question", "parts": [{"type": "markdown", "payload": {"content": "kept"}}]}},
        )

        asyncio.run(session.add_items([{"role": "user", "content": "cancelled question"}]))
        sm.save_message_contents(
            session_id,
            {
                "cancelled": {
                    "text": "cancelled question",
                    "parts": [{"type": "markdown", "payload": {"content": "cancelled"}}],
                }
            },
            previous_message_id=checkpoint.max_message_id,
        )
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO turn_usage "
                "(session_id, branch_id, user_turn_number, total_tokens) VALUES (?, 'main', 2, 99)",
                (session_id,),
            )
            conn.execute(SessionManager._RUNNING_TURN_USAGE_DDL)
            conn.execute(
                "INSERT INTO running_turn_usage "
                "(session_id, user_turn_number, cumulative_json, context_length) "
                "VALUES (?, 2, '{}', 1000)",
                (session_id,),
            )
            conn.execute(SessionManager._USER_MESSAGE_CONTEXT_DDL)
            conn.execute(
                "INSERT INTO user_message_context (session_id, user_turn_number, context_json) VALUES (?, 2, '{}')",
                (session_id,),
            )
            conn.commit()

        sm.rollback_turn(session_id, checkpoint)

        assert asyncio.run(session.get_items()) == [
            {"role": "user", "content": "kept question"},
            {"role": "assistant", "content": "kept answer"},
        ]
        with sqlite3.connect(db_path) as conn:
            contents = conn.execute(
                "SELECT contents_json FROM chat_message_contents WHERE session_id = ?", (session_id,)
            ).fetchall()
            assert len(contents) == 1
            assert json.loads(contents[0][0]) == [{"type": "markdown", "payload": {"content": "kept"}}]
            assert (
                conn.execute("SELECT COUNT(*) FROM agent_messages WHERE session_id = ?", (session_id,)).fetchone()[0]
                == 2
            )
            assert (
                conn.execute("SELECT COUNT(*) FROM message_structure WHERE session_id = ?", (session_id,)).fetchone()[0]
                == 2
            )
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM message_structure s "
                    "LEFT JOIN agent_messages m ON m.id = s.message_id WHERE m.id IS NULL"
                ).fetchone()[0]
                == 0
            )
            assert (
                conn.execute("SELECT COUNT(*) FROM turn_usage WHERE session_id = ?", (session_id,)).fetchone()[0] == 0
            )
            assert (
                conn.execute("SELECT COUNT(*) FROM running_turn_usage WHERE session_id = ?", (session_id,)).fetchone()[
                    0
                ]
                == 0
            )
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM user_message_context WHERE session_id = ?", (session_id,)
                ).fetchone()[0]
                == 0
            )

    # -- clear_session --

    def test_clear_session_removes_messages(self, sm):
        """clear_session removes all messages from the session's database."""
        session_id = "clear-me"
        sm.get_session(session_id)
        _insert_messages(
            sm.session_dir,
            session_id,
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there"},
            ],
        )
        assert _count_messages(sm.session_dir, session_id) == 2

        # SessionManager.clear_session delegates to AdvancedSQLiteSession.clear_session.
        sm.clear_session(session_id)

        remaining = _count_messages(sm.session_dir, session_id)
        assert remaining == 0

    def test_clear_session_non_cached_does_not_raise(self, sm):
        """clear_session on a session not in cache does not raise."""
        # Should just log a warning and not raise
        sm.clear_session("non-existent-session")
        assert "non-existent-session" not in sm._sessions

    # -- delete_session --

    def test_delete_session_removes_db_file(self, sm):
        """delete_session removes the .db file from disk."""
        session_id = "delete-me"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")
        assert os.path.isfile(db_path)

        sm.delete_session(session_id)
        assert not os.path.isfile(db_path)
        assert session_id not in sm._sessions

    def test_delete_session_removes_from_cache(self, sm):
        """delete_session removes the session from the internal cache."""
        sm.get_session("to-delete")
        assert "to-delete" in sm._sessions

        sm.delete_session("to-delete")
        assert "to-delete" not in sm._sessions

    def test_delete_session_closes_cached_connections(self, sm):
        """delete_session closes the cached session before removing its files."""
        session = sm.get_session("delete-open")
        connections = _open_connections_from_worker_threads(session)

        sm.delete_session("delete-open")

        assert "delete-open" not in sm._sessions
        for conn in connections:
            with pytest.raises(sqlite3.ProgrammingError):
                conn.execute("SELECT 1")

    def test_delete_session_non_cached_does_not_raise(self, sm):
        """delete_session for a session not in cache does not raise."""
        sm.delete_session("never-existed")
        assert "never-existed" not in sm._sessions

    def test_delete_session_invalid_id_raises(self, sm):
        """delete_session raises ValueError for invalid session IDs."""
        with pytest.raises(ValueError, match="Invalid session ID"):
            sm.delete_session("bad/session")

    def test_delete_session_removes_compact_archive_dir(self, sm):
        """The compact subsystem writes archives to ``{session_dir}/{sid}/``
        next to the ``.db`` file. Deleting the session must rmtree that
        directory too — otherwise abandoned history dumps and tool I/O
        archives would accumulate indefinitely as sessions are recycled.
        """
        session_id = "with-archive"
        sm.get_session(session_id)  # forces ``.db`` creation
        # Simulate what ``path_manager.session_data_dir`` would create:
        # ``{session_dir}/{sid}/data/`` plus a file inside.
        archive_dir = Path(sm.session_dir) / session_id / "data"
        archive_dir.mkdir(parents=True, exist_ok=True)
        archived = archive_dir / "000001_args_test.json"
        archived.write_text('{"_archived": true}')
        assert archived.exists()

        sm.delete_session(session_id)

        # The whole ``{sid}/`` directory must be gone — not just the .db.
        assert not (Path(sm.session_dir) / session_id).exists()
        assert not archived.exists()

    # -- list_sessions --

    def test_list_sessions_empty(self, sm):
        """list_sessions returns empty list when no sessions exist."""
        result = sm.list_sessions()
        assert isinstance(result, list)
        assert len(result) == 0

    def test_list_sessions_returns_session_ids(self, sm):
        """list_sessions returns IDs of all sessions with .db files."""
        sm.get_session("session-a")
        sm.get_session("session-b")
        sm.get_session("session-c")

        result = sm.list_sessions()
        assert len(result) == 3
        assert set(result) == {"session-a", "session-b", "session-c"}

    def test_list_sessions_with_limit(self, sm):
        """list_sessions respects the limit parameter."""
        for i in range(5):
            sm.get_session(f"limited-{i}")

        result = sm.list_sessions(limit=3)
        assert len(result) == 3

    def test_list_sessions_sort_by_modified(self, sm):
        """list_sessions with sort_by_modified returns newest first."""
        sm.get_session("old-session")
        # Touch the file to give it an older mtime
        old_path = os.path.join(sm.session_dir, "old-session.db")
        os.utime(old_path, (1000000, 1000000))

        sm.get_session("new-session")
        new_path = os.path.join(sm.session_dir, "new-session.db")
        os.utime(new_path, (1000100, 1000100))

        result = sm.list_sessions(sort_by_modified=True)
        assert len(result) == 2
        assert result[0] == "new-session"
        assert result[1] == "old-session"

    def test_list_sessions_sort_by_modified_with_limit(self, sm):
        """list_sessions with sort_by_modified and limit returns newest N."""
        for i in range(5):
            sm.get_session(f"sorted-{i}")
            db_path = os.path.join(sm.session_dir, f"sorted-{i}.db")
            os.utime(db_path, (1000000 + i * 100, 1000000 + i * 100))

        result = sm.list_sessions(limit=2, sort_by_modified=True)
        assert len(result) == 2
        # The newest should be sorted-4 (highest mtime)
        assert result[0] == "sorted-4"

    def test_list_sessions_page_filters_before_stat_and_orders_deep_pages(self, sm, monkeypatch):
        """list_sessions_page skips stat() for unrelated agents and returns exact totals & ordering."""
        for i in range(4):
            sm.get_session(f"gen_sql_session_{i}")
            os.utime(os.path.join(sm.session_dir, f"gen_sql_session_{i}.db"), (1000000 + i * 100, 1000000 + i * 100))
        for i in range(6):
            sm.get_session(f"chat_session_{i}")
            os.utime(os.path.join(sm.session_dir, f"chat_session_{i}.db"), (2000000 + i * 100, 2000000 + i * 100))
        sm.get_session("legacy-chat")
        os.utime(os.path.join(sm.session_dir, "legacy-chat.db"), (2001000, 2001000))
        with open(os.path.join(sm.session_dir, "notes.txt"), "w") as handle:
            handle.write("ignored")

        statted: list[str] = []
        real_scandir = os.scandir

        class _TrackedEntry:
            def __init__(self, entry):
                self._entry = entry
                self.name = entry.name

            def stat(self, *args, **kwargs):
                statted.append(self.name)
                return self._entry.stat(*args, **kwargs)

        class _TrackedScan:
            def __init__(self, ctx):
                self._ctx = ctx

            def __enter__(self):
                self._it = self._ctx.__enter__()
                return (_TrackedEntry(e) for e in self._it)

            def __exit__(self, *exc):
                return self._ctx.__exit__(*exc)

        monkeypatch.setattr(os, "scandir", lambda path: _TrackedScan(real_scandir(path)))

        page, total = sm.list_sessions_page(offset=1, limit=2, sort_by_modified=True, agent_name="gen_sql")
        assert total == 4
        assert page == ["gen_sql_session_2", "gen_sql_session_1"]
        assert set(statted) == {f"gen_sql_session_{i}.db" for i in range(4)}

        # Deep page past total returns empty list with exact total.
        empty_page, total_deep = sm.list_sessions_page(offset=10, limit=2, sort_by_modified=True, agent_name="gen_sql")
        assert empty_page == []
        assert total_deep == 4

        # Default chat filter includes legacy prefix-less sessions and skips gen_sql stats.
        statted.clear()
        chat_page, chat_total = sm.list_sessions_page(offset=0, limit=2, sort_by_modified=True, agent_name="chat")
        assert chat_total == 7
        assert chat_page == ["legacy-chat", "chat_session_5"]
        assert not any(name.startswith("gen_sql_session_") for name in statted)

    # -- session_exists --

    def test_session_exists_false_for_missing(self, sm):
        """session_exists returns False when no .db file exists."""
        assert sm.session_exists("no-such-session") is False

    def test_session_exists_false_for_empty_db(self, sm):
        """session_exists returns False when DB exists but has no data."""
        sm.get_session("empty-session")
        # The DB file exists but has no messages and no session record
        assert sm.session_exists("empty-session") is False

    def test_session_exists_true_with_messages(self, sm):
        """session_exists returns True when the session has messages."""
        session_id = "has-data"
        sm.get_session(session_id)
        _insert_messages(
            sm.session_dir,
            session_id,
            [
                {"role": "user", "content": "Hello"},
            ],
        )
        assert sm.session_exists(session_id) is True

    def test_session_exists_true_with_session_record(self, sm):
        """session_exists returns True when agent_sessions has a record even without messages."""
        session_id = "has-session-record"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            conn.commit()
        assert sm.session_exists(session_id) is True

    def test_session_exists_invalid_id_raises(self, sm):
        """session_exists raises ValueError for invalid session IDs."""
        with pytest.raises(ValueError, match="Invalid session ID"):
            sm.session_exists("bad session!")

    # -- get_session_info --

    def test_get_session_info_nonexistent(self, sm):
        """get_session_info returns exists=False for nonexistent sessions."""
        info = sm.get_session_info("no-such-session")
        assert info["exists"] is False
        assert "session_id" not in info

    def test_get_session_info_with_messages(self, sm):
        """get_session_info returns detailed info including message count and user messages."""
        session_id = "info-session"
        sm.get_session(session_id)

        # Insert a session record and messages
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            conn.commit()

        _insert_messages(
            sm.session_dir,
            session_id,
            [
                {"role": "user", "content": "What is SQL?", "created_at": "2025-01-01T00:00:00"},
                {"role": "assistant", "content": "SQL is a query language.", "created_at": "2025-01-01T00:00:01"},
                {"role": "user", "content": "Show me an example.", "created_at": "2025-01-01T00:00:02"},
                {"role": "assistant", "content": "SELECT * FROM table;", "created_at": "2025-01-01T00:00:03"},
            ],
        )

        info = sm.get_session_info(session_id)

        assert info["exists"] is True
        assert info["session_id"] == session_id
        assert info["message_count"] == 4
        assert info["item_count"] == 4
        assert info["first_user_message"] == "What is SQL?"
        assert info["latest_user_message"] == "Show me an example."
        assert "file_size" in info
        assert info["file_size"] > 0

    def test_get_session_info_orders_user_messages_within_one_second(self, sm):
        """Messages of one turn share a timestamp, and the scan still has to order them.

        SQLite's ``CURRENT_TIMESTAMP`` has one-second resolution, so a real
        turn writes every row with the same value. Ordering on the timestamp
        alone leaves them tied, and the reverse scan that looks for the opening
        message walks forwards instead — swapping first and latest.
        """
        session_id = "same-second"
        sm.get_session(session_id)
        _insert_messages(
            sm.session_dir,
            session_id,
            [
                {"role": "user", "content": "FIRST", "created_at": "2025-01-01T00:00:00"},
                {"role": "assistant", "content": "answer one", "created_at": "2025-01-01T00:00:00"},
                {"role": "user", "content": "SECOND", "created_at": "2025-01-01T00:00:00"},
                {"role": "assistant", "content": "answer two", "created_at": "2025-01-01T00:00:00"},
            ],
        )

        info = sm.get_session_info(session_id)

        assert info["first_user_message"] == "FIRST"
        assert info["latest_user_message"] == "SECOND"

    def test_get_session_info_db_path(self, sm):
        """get_session_info returns the correct db_path."""
        session_id = "path-check"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            conn.commit()

        info = sm.get_session_info(session_id)
        assert info["db_path"] == db_path
        assert info["exists"] is True

    def test_get_session_info_invalid_id_raises(self, sm):
        """get_session_info raises ValueError for invalid session IDs."""
        with pytest.raises(ValueError, match="Invalid session ID"):
            sm.get_session_info("bad id!")

    def test_get_session_info_no_session_record(self, sm):
        """get_session_info works even when only messages exist (no session record)."""
        session_id = "msgs-only"
        sm.get_session(session_id)
        _insert_messages(
            sm.session_dir,
            session_id,
            [
                {"role": "user", "content": "Hello", "created_at": "2025-06-01T00:00:00"},
            ],
        )

        info = sm.get_session_info(session_id)
        assert info["exists"] is True
        assert info["message_count"] == 1
        assert info["latest_user_message"] == "Hello"
        assert info["first_user_message"] == "Hello"

    def test_get_session_info_total_tokens_default_zero(self, sm):
        """get_session_info returns total_tokens=0 when no turn_usage table data exists."""
        session_id = "no-tokens"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            conn.commit()

        info = sm.get_session_info(session_id)
        assert info["total_tokens"] == 0

    def test_get_session_info_with_malformed_message(self, sm):
        """get_session_info skips malformed JSON messages without crashing."""
        session_id = "malformed-msgs"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            # Insert valid message
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                (session_id, json.dumps({"role": "user", "content": "Good message"}), "2025-01-01T00:00:00"),
            )
            # Insert malformed message
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                (session_id, "not-valid-json{{{", "2025-01-01T00:00:01"),
            )
            conn.commit()

        info = sm.get_session_info(session_id)
        assert info["exists"] is True
        assert info["message_count"] == 2
        # The valid user message should still be found
        assert info["latest_user_message"] == "Good message"

    # -- close_all_sessions --

    def test_close_all_sessions_empties_cache(self, sm):
        """close_all_sessions removes all sessions from the internal cache."""
        sm.get_session("s1")
        sm.get_session("s2")
        sm.get_session("s3")
        assert len(sm._sessions) == 3

        sm.close_all_sessions()
        assert len(sm._sessions) == 0

    def test_close_all_sessions_on_empty_cache(self, sm):
        """close_all_sessions on an empty cache does not raise."""
        assert len(sm._sessions) == 0
        sm.close_all_sessions()
        assert len(sm._sessions) == 0

    def test_close_all_sessions_does_not_delete_db_files(self, sm):
        """close_all_sessions removes from cache but preserves .db files on disk."""
        sm.get_session("persist-1")
        sm.get_session("persist-2")
        db1 = os.path.join(sm.session_dir, "persist-1.db")
        db2 = os.path.join(sm.session_dir, "persist-2.db")
        assert os.path.isfile(db1)
        assert os.path.isfile(db2)

        sm.close_all_sessions()
        assert os.path.isfile(db1)
        assert os.path.isfile(db2)

    def test_close_all_sessions_closes_connections_while_session_is_referenced(self, sm_custom):
        """Connections close even when a caller still holds the session object.

        The SDK keeps one connection per worker thread until ``close()``; a
        dropped-but-referenced session previously kept them all open.
        """
        session = sm_custom.get_session("chat_session_leaky")
        connections = _open_connections_from_worker_threads(session)

        sm_custom.close_all_sessions()

        for conn in connections:
            with pytest.raises(sqlite3.ProgrammingError):
                conn.execute("SELECT 1")
        assert session._connections == set()

    def test_close_all_sessions_keeps_closing_after_a_failure(self, sm_custom):
        """One session failing to close does not leave the others open."""
        broken = sm_custom.get_session("broken")
        healthy = sm_custom.get_session("healthy")
        connections = _open_connections_from_worker_threads(healthy)

        def fail():
            raise RuntimeError("close failed")

        broken.close = fail
        sm_custom.close_all_sessions()

        for conn in connections:
            with pytest.raises(sqlite3.ProgrammingError):
                conn.execute("SELECT 1")
        assert sm_custom._sessions == {}

    @pytest.mark.asyncio
    async def test_aclose_all_sessions_waits_for_the_sqlite_lock_off_the_event_loop(self, sm_custom):
        """A close blocked on the session lock must not stall other coroutines on the loop."""
        session = sm_custom.get_session("busy")
        await session.add_items([{"role": "user", "content": "hello"}])
        connections = list(session._connections)
        lock_held, release = threading.Event(), threading.Event()

        def hold_session_lock():
            with session._lock:
                lock_held.set()
                release.wait(5)

        holder = threading.Thread(target=hold_session_lock)
        holder.start()
        assert lock_held.wait(5)

        closing = asyncio.create_task(sm_custom.aclose_all_sessions())
        started = time.monotonic()
        await asyncio.sleep(0.01)
        tick = time.monotonic() - started
        still_waiting = not closing.done()
        release.set()
        await closing
        holder.join(5)

        assert tick < 0.5
        assert still_waiting
        assert sm_custom._sessions == {}
        for conn in connections:
            with pytest.raises(sqlite3.ProgrammingError):
                conn.execute("SELECT 1")


# ===========================================================================
# TestRewindSession
# ===========================================================================


class TestRewindSession:
    """Tests for SessionManager.rewind_session with real SQLite data."""

    def _setup_source_session(self, sm, session_id, messages):
        """Create a source session and populate it with messages."""
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            for idx, msg in enumerate(messages):
                created_at = msg.get("created_at", f"2025-01-01T00:00:{idx:02d}")
                msg_copy = {k: v for k, v in msg.items() if k != "created_at"}
                conn.execute(
                    "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                    (session_id, json.dumps(msg_copy), created_at),
                )
            conn.commit()

    def test_rewind_keeps_first_turn_with_response(self, sm):
        """Rewind to turn 1 with include_assistant_response=True keeps user+assistant."""
        source_id = "chat_session_abc12345"
        self._setup_source_session(
            sm,
            source_id,
            [
                {"role": "user", "content": "Turn 1 question", "created_at": "2025-01-01T00:00:00"},
                {"role": "assistant", "content": "Turn 1 answer", "created_at": "2025-01-01T00:00:01"},
                {"role": "user", "content": "Turn 2 question", "created_at": "2025-01-01T00:00:02"},
                {"role": "assistant", "content": "Turn 2 answer", "created_at": "2025-01-01T00:00:03"},
            ],
        )

        new_id = sm.rewind_session(source_id, up_to_user_turn=1, include_assistant_response=True)

        assert new_id.startswith("chat_session_")
        assert new_id != source_id
        msgs = _read_messages(sm.session_dir, new_id)
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[0]["content"] == "Turn 1 question"
        assert msgs[1]["role"] == "assistant"
        assert msgs[1]["content"] == "Turn 1 answer"

    def test_rewind_keeps_first_turn_without_response(self, sm):
        """Rewind to turn 1 with include_assistant_response=False keeps only the user message."""
        source_id = "chat_session_noassist"
        self._setup_source_session(
            sm,
            source_id,
            [
                {"role": "user", "content": "Q1", "created_at": "2025-01-01T00:00:00"},
                {"role": "assistant", "content": "A1", "created_at": "2025-01-01T00:00:01"},
                {"role": "user", "content": "Q2", "created_at": "2025-01-01T00:00:02"},
                {"role": "assistant", "content": "A2", "created_at": "2025-01-01T00:00:03"},
            ],
        )

        new_id = sm.rewind_session(source_id, up_to_user_turn=1, include_assistant_response=False)

        msgs = _read_messages(sm.session_dir, new_id)
        assert len(msgs) == 1
        assert msgs[0]["role"] == "user"
        assert msgs[0]["content"] == "Q1"

    def test_rewind_keeps_two_turns(self, sm):
        """Rewind to turn 2 keeps both user+assistant pairs for turns 1 and 2."""
        source_id = "chat_session_two"
        self._setup_source_session(
            sm,
            source_id,
            [
                {"role": "user", "content": "Q1", "created_at": "2025-01-01T00:00:00"},
                {"role": "assistant", "content": "A1", "created_at": "2025-01-01T00:00:01"},
                {"role": "user", "content": "Q2", "created_at": "2025-01-01T00:00:02"},
                {"role": "assistant", "content": "A2", "created_at": "2025-01-01T00:00:03"},
                {"role": "user", "content": "Q3", "created_at": "2025-01-01T00:00:04"},
                {"role": "assistant", "content": "A3", "created_at": "2025-01-01T00:00:05"},
            ],
        )

        new_id = sm.rewind_session(source_id, up_to_user_turn=2, include_assistant_response=True)

        msgs = _read_messages(sm.session_dir, new_id)
        assert len(msgs) == 4
        assert msgs[0]["content"] == "Q1"
        assert msgs[1]["content"] == "A1"
        assert msgs[2]["content"] == "Q2"
        assert msgs[3]["content"] == "A2"

    def test_rewind_preserves_node_type_in_new_id(self, sm):
        """Rewind preserves the node type prefix from source_session_id."""
        source_id = "gen_sql_session_src001"
        self._setup_source_session(
            sm,
            source_id,
            [
                {"role": "user", "content": "Q1", "created_at": "2025-01-01T00:00:00"},
                {"role": "assistant", "content": "A1", "created_at": "2025-01-01T00:00:01"},
            ],
        )

        new_id = sm.rewind_session(source_id, up_to_user_turn=1)
        assert new_id.startswith("gen_sql_session_")
        assert new_id != source_id

    def test_rewind_no_session_prefix_uses_chat(self, sm):
        """Rewind on a session ID without '_session_' defaults to 'chat' prefix."""
        source_id = "plain-session"
        self._setup_source_session(
            sm,
            source_id,
            [
                {"role": "user", "content": "Q1", "created_at": "2025-01-01T00:00:00"},
            ],
        )

        new_id = sm.rewind_session(source_id, up_to_user_turn=1)
        assert new_id.startswith("chat_session_")

    def test_rewind_new_session_is_cached(self, sm):
        """Rewound session is stored in the session cache."""
        source_id = "chat_session_cached"
        self._setup_source_session(
            sm,
            source_id,
            [
                {"role": "user", "content": "Q1", "created_at": "2025-01-01T00:00:00"},
            ],
        )

        new_id = sm.rewind_session(source_id, up_to_user_turn=1)
        assert new_id in sm._sessions
        assert isinstance(sm._sessions[new_id], AdvancedSQLiteSession)

    def test_rewind_creates_new_db_file(self, sm):
        """Rewind creates a new .db file on disk."""
        source_id = "chat_session_newdb"
        self._setup_source_session(
            sm,
            source_id,
            [
                {"role": "user", "content": "Q1", "created_at": "2025-01-01T00:00:00"},
            ],
        )

        new_id = sm.rewind_session(source_id, up_to_user_turn=1)
        new_db_path = os.path.join(sm.session_dir, f"{new_id}.db")
        assert os.path.isfile(new_db_path)

    def test_rewind_beyond_existing_turns_keeps_all(self, sm):
        """Rewind to a turn beyond the actual count keeps all messages."""
        source_id = "chat_session_beyond"
        self._setup_source_session(
            sm,
            source_id,
            [
                {"role": "user", "content": "Q1", "created_at": "2025-01-01T00:00:00"},
                {"role": "assistant", "content": "A1", "created_at": "2025-01-01T00:00:01"},
            ],
        )

        new_id = sm.rewind_session(source_id, up_to_user_turn=99)
        msgs = _read_messages(sm.session_dir, new_id)
        assert len(msgs) == 2
        assert msgs[0]["content"] == "Q1"
        assert msgs[1]["content"] == "A1"

    def test_rewind_with_malformed_json_messages(self, sm):
        """Rewind skips malformed JSON messages during turn counting but still copies them."""
        source_id = "chat_session_malform"
        sm.get_session(source_id)
        db_path = os.path.join(sm.session_dir, f"{source_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (source_id,))
            # Insert malformed message
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                (source_id, "not-json{{{", "2025-01-01T00:00:00"),
            )
            # Insert valid user message
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                (source_id, json.dumps({"role": "user", "content": "Valid Q"}), "2025-01-01T00:00:01"),
            )
            # Insert valid assistant message
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                (source_id, json.dumps({"role": "assistant", "content": "Valid A"}), "2025-01-01T00:00:02"),
            )
            conn.commit()

        new_id = sm.rewind_session(source_id, up_to_user_turn=1, include_assistant_response=True)
        # Count raw messages (including malformed) rather than using _read_messages
        count = _count_messages(sm.session_dir, new_id)
        # All 3 messages are kept (malformed + user + assistant), turn counting skips malformed
        assert count == 3
        assert new_id.startswith("chat_session_")


# ===========================================================================
# TestSessionManagerEdgeCases
# ===========================================================================


class TestSessionManagerEdgeCases:
    """Edge case and error path tests for SessionManager."""

    def test_rewind_nonexistent_source_raises_file_not_found(self, sm):
        """Rewind on a source session with no .db file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="Source session database not found"):
            sm.rewind_session("nonexistent-source", up_to_user_turn=1)

    def test_rewind_zero_turn_raises_value_error(self, sm):
        """Rewind with up_to_user_turn=0 raises ValueError."""
        with pytest.raises(ValueError, match="up_to_user_turn must be >= 1"):
            sm.rewind_session("any-session", up_to_user_turn=0)

    def test_rewind_negative_turn_raises_value_error(self, sm):
        """Rewind with negative up_to_user_turn raises ValueError."""
        with pytest.raises(ValueError, match="up_to_user_turn must be >= 1"):
            sm.rewind_session("any-session", up_to_user_turn=-5)

    def test_rewind_invalid_source_id_raises_value_error(self, sm):
        """Rewind with an invalid source session ID raises ValueError."""
        with pytest.raises(ValueError, match="Invalid session ID"):
            sm.rewind_session("bad session!", up_to_user_turn=1)

    def test_get_session_multiple_different_sessions(self, sm):
        """Multiple get_session calls with different IDs create independent sessions."""
        s1 = sm.get_session("independent-1")
        s2 = sm.get_session("independent-2")
        assert s1 is not s2
        assert s1.session_id != s2.session_id
        assert len(sm._sessions) == 2

    def test_delete_session_then_recreate(self, sm):
        """Deleting and recreating a session produces a fresh session."""
        session_id = "recreate-me"
        session1 = sm.get_session(session_id)
        _insert_messages(
            sm.session_dir,
            session_id,
            [
                {"role": "user", "content": "Hello"},
            ],
        )
        assert _count_messages(sm.session_dir, session_id) == 1

        sm.delete_session(session_id)
        session2 = sm.get_session(session_id)

        # New session should be a different object
        assert session1 is not session2
        # New session DB should be empty (no messages from old session)
        assert _count_messages(sm.session_dir, session_id) == 0

    def test_list_sessions_ignores_non_db_files(self, sm):
        """list_sessions only returns .db files, ignoring other file types."""
        sm.get_session("real-session")
        # Create a non-.db file in the session directory
        bogus_path = os.path.join(sm.session_dir, "notes.txt")
        with open(bogus_path, "w") as f:
            f.write("not a database")

        result = sm.list_sessions()
        assert "real-session" in result
        assert "notes" not in result
        assert len(result) == 1

    def test_list_sessions_limit_one(self, sm):
        """list_sessions with limit=1 returns exactly one session."""
        sm.get_session("s1")
        sm.get_session("s2")
        sm.get_session("s3")

        result = sm.list_sessions(limit=1)
        assert len(result) == 1
        assert result[0] in {"s1", "s2", "s3"}

    def test_session_exists_after_delete(self, sm):
        """session_exists returns False after a session is deleted."""
        session_id = "exists-then-gone"
        sm.get_session(session_id)
        _insert_messages(
            sm.session_dir,
            session_id,
            [
                {"role": "user", "content": "Hello"},
            ],
        )
        assert sm.session_exists(session_id) is True

        sm.delete_session(session_id)
        assert sm.session_exists(session_id) is False

    def test_get_session_info_file_info_present(self, sm):
        """get_session_info includes file_size and file_modified for existing sessions."""
        session_id = "file-info"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            conn.commit()

        info = sm.get_session_info(session_id)
        assert "file_size" in info
        assert "file_modified" in info
        assert isinstance(info["file_size"], int)
        assert isinstance(info["file_modified"], float)

    def test_rewind_empty_source_session_raises_value_error(self, sm):
        """Rewind from a source session with no messages raises ValueError."""
        source_id = "chat_session_empty"
        sm.get_session(source_id)
        # DB file exists but has no messages -- rewind should raise ValueError
        # because kept_rows will be empty
        with pytest.raises(ValueError, match="No messages to keep"):
            sm.rewind_session(source_id, up_to_user_turn=1)

    def test_get_session_info_only_assistant_messages(self, sm):
        """get_session_info handles sessions with only assistant messages (no user messages)."""
        session_id = "only-assistant"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                (session_id, json.dumps({"role": "assistant", "content": "I am an assistant"}), "2025-01-01T00:00:00"),
            )
            conn.commit()

        info = sm.get_session_info(session_id)
        assert info["exists"] is True
        assert info["message_count"] == 1
        assert info["latest_user_message"] is None
        assert info["first_user_message"] is None

    def test_rewind_turn_two_without_response(self, sm):
        """Rewind to turn 2 with include_assistant_response=False keeps users 1+2 and assistant 1."""
        source_id = "chat_session_t2noasst"
        sm.get_session(source_id)
        db_path = os.path.join(sm.session_dir, f"{source_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (source_id,))
            msgs = [
                (json.dumps({"role": "user", "content": "Q1"}), "2025-01-01T00:00:00"),
                (json.dumps({"role": "assistant", "content": "A1"}), "2025-01-01T00:00:01"),
                (json.dumps({"role": "user", "content": "Q2"}), "2025-01-01T00:00:02"),
                (json.dumps({"role": "assistant", "content": "A2"}), "2025-01-01T00:00:03"),
                (json.dumps({"role": "user", "content": "Q3"}), "2025-01-01T00:00:04"),
            ]
            for msg_data, ts in msgs:
                conn.execute(
                    "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                    (source_id, msg_data, ts),
                )
            conn.commit()

        new_id = sm.rewind_session(source_id, up_to_user_turn=2, include_assistant_response=False)
        new_msgs = _read_messages(sm.session_dir, new_id)
        # Should include Q1, A1, Q2 (3 messages: up to and including user turn 2, no assistant after it)
        assert len(new_msgs) == 3
        assert new_msgs[0]["content"] == "Q1"
        assert new_msgs[1]["content"] == "A1"
        assert new_msgs[2]["content"] == "Q2"

    def test_rewind_malformed_json_messages_skipped(self, sm):
        """rewind_session gracefully skips malformed JSON messages when filtering turns."""
        source_id = "chat_session_malformed"
        sm.get_session(source_id)
        db_path = os.path.join(sm.session_dir, f"{source_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (source_id,))
            msgs = [
                (json.dumps({"role": "user", "content": "Q1"}), "2025-01-01T00:00:00"),
                ("not valid json {{{", "2025-01-01T00:00:01"),
                (json.dumps({"role": "assistant", "content": "A1"}), "2025-01-01T00:00:02"),
                (json.dumps({"role": "user", "content": "Q2"}), "2025-01-01T00:00:03"),
                (json.dumps({"role": "assistant", "content": "A2"}), "2025-01-01T00:00:04"),
            ]
            for msg_data, ts in msgs:
                conn.execute(
                    "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                    (source_id, msg_data, ts),
                )
            conn.commit()

        # Rewind to turn 1 without assistant response — malformed message should be skipped
        new_id = sm.rewind_session(source_id, up_to_user_turn=1, include_assistant_response=False)
        new_msgs = _read_messages(sm.session_dir, new_id)
        # Should include Q1 only (malformed message is before it so also included in copy, but cutoff at user turn 1)
        assert len(new_msgs) >= 1
        assert new_msgs[0]["content"] == "Q1"

    def test_rewind_malformed_json_before_first_user_turn(self, sm):
        """rewind_session with malformed JSON BEFORE the first user turn triggers the except handler (lines 192-193)."""
        source_id = "chat_session_malformed_before_user"
        sm.get_session(source_id)
        db_path = os.path.join(sm.session_dir, f"{source_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (source_id,))
            msgs = [
                # Malformed JSON BEFORE the first user message
                ("not valid json {{{", "2025-01-01T00:00:00"),
                (json.dumps({"role": "user", "content": "Q1"}), "2025-01-01T00:00:01"),
                (json.dumps({"role": "assistant", "content": "A1"}), "2025-01-01T00:00:02"),
                (json.dumps({"role": "user", "content": "Q2"}), "2025-01-01T00:00:03"),
                (json.dumps({"role": "assistant", "content": "A2"}), "2025-01-01T00:00:04"),
            ]
            for msg_data, ts in msgs:
                conn.execute(
                    "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                    (source_id, msg_data, ts),
                )
            conn.commit()

        # Rewind to turn 1 without assistant response — the malformed JSON before Q1
        # triggers the except handler on lines 192-193 when iterating to find cutoff
        new_id = sm.rewind_session(source_id, up_to_user_turn=1, include_assistant_response=False)
        # Use _count_messages instead of _read_messages because the kept rows include
        # the malformed JSON row which cannot be parsed by json.loads
        count = _count_messages(sm.session_dir, new_id)
        # Should include malformed message (index 0) + Q1 (index 1) = 2 messages
        assert count == 2

    def test_get_session_info_malformed_json_in_messages(self, sm):
        """get_session_info handles malformed JSON in message_data gracefully."""
        session_id = "info-malformed"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            # Insert a malformed JSON message followed by valid ones
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                (session_id, "not valid json", "2025-01-01T00:00:00"),
            )
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                (session_id, json.dumps({"role": "user", "content": "Valid question"}), "2025-01-01T00:00:01"),
            )
            conn.commit()

        info = sm.get_session_info(session_id)
        assert info["exists"] is True
        assert info["message_count"] == 2
        # The valid user message should be found despite the malformed one
        assert info["latest_user_message"] == "Valid question"


# ===========================================================================
# TestSessionManagerCustomDir  (SaaS session_dir parameter)
# ===========================================================================


class TestSessionManagerCustomDir:
    """Tests for SessionManager(session_dir=custom_path) - SaaS per-project isolation."""

    def test_custom_dir_is_used_instead_of_default(self, tmp_path):
        """When session_dir is provided, it is used as the session directory directly."""
        custom_dir = str(tmp_path / "my_project" / "sessions")
        manager = SessionManager(session_dir=custom_dir)
        try:
            assert manager.session_dir == custom_dir
        finally:
            manager.close_all_sessions()

    def test_custom_dir_is_created_on_init(self, tmp_path):
        """SessionManager creates the custom directory if it does not yet exist."""
        custom_dir = str(tmp_path / "saas" / "project_abc" / "sessions")
        assert not os.path.exists(custom_dir)

        manager = SessionManager(session_dir=custom_dir)
        try:
            assert os.path.isdir(custom_dir)
        finally:
            manager.close_all_sessions()

    def test_custom_dir_does_not_use_path_manager(self, tmp_path):
        """When session_dir is provided, path_manager is never imported/called."""
        custom_dir = str(tmp_path / "isolated_sessions")
        manager = SessionManager(session_dir=custom_dir)
        try:
            # The session_dir should be exactly the custom path, not the global default
            assert "isolated_sessions" in manager.session_dir
        finally:
            manager.close_all_sessions()

    def test_custom_dir_stores_sessions(self, sm_custom, tmp_path):
        """Sessions created in a custom-dir manager are stored in the custom directory."""
        session_id = "proj-session-1"
        sm_custom.get_session(session_id)
        db_path = os.path.join(sm_custom.session_dir, f"{session_id}.db")
        assert os.path.isfile(db_path)

    def test_custom_dir_session_is_isolated_from_default(self, tmp_path, real_agent_config):
        """Sessions in a custom dir are isolated from the default session dir."""
        custom_dir = str(tmp_path / "project_x" / "sessions")
        custom_manager = SessionManager(session_dir=custom_dir)
        default_manager = SessionManager()

        try:
            custom_manager.get_session("unique-project-session")

            # The default manager should not see sessions from the custom dir
            default_sessions = default_manager.list_sessions()
            assert "unique-project-session" not in default_sessions

            # The custom manager should see its session
            custom_sessions = custom_manager.list_sessions()
            assert "unique-project-session" in custom_sessions
        finally:
            custom_manager.close_all_sessions()
            default_manager.close_all_sessions()

    def test_custom_dir_list_sessions_returns_correct_ids(self, sm_custom):
        """list_sessions on a custom-dir manager returns only its own sessions."""
        sm_custom.get_session("session-a")
        sm_custom.get_session("session-b")

        result = sm_custom.list_sessions()
        assert set(result) == {"session-a", "session-b"}

    def test_custom_dir_session_exists_check(self, sm_custom):
        """session_exists works correctly for sessions in the custom directory."""
        session_id = "custom-exists-check"
        assert sm_custom.session_exists(session_id) is False

        sm_custom.get_session(session_id)
        # DB file exists but is empty — session_exists returns False (no messages/record)
        assert sm_custom.session_exists(session_id) is False

        # Insert a session record to make it exist
        db_path = os.path.join(sm_custom.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            conn.commit()
        assert sm_custom.session_exists(session_id) is True

    def test_saas_style_project_path(self, tmp_path):
        """Simulates SaaS use: {home}/{project_id}/sessions as session_dir directly."""
        home = str(tmp_path)
        project_id = "proj-42"
        saas_session_dir = os.path.join(home, project_id, "sessions")

        manager = SessionManager(session_dir=saas_session_dir)
        try:
            assert os.path.isdir(manager.session_dir)
            assert manager.session_dir == saas_session_dir

            # Create and verify a session
            manager.get_session("user-abc")
            assert "user-abc" in manager.list_sessions()
        finally:
            manager.close_all_sessions()

    def test_none_session_dir_falls_back_to_default(self, real_agent_config):
        """SessionManager(session_dir=None) uses the default path_manager sessions dir directly."""
        manager = SessionManager(session_dir=None)
        try:
            # Default lives under the project-sharded ``sessions/{project_name}/``
            # tree. Assert the path contains the ``sessions`` segment and the
            # directory exists; sharding appends a project subdir after it.
            assert os.path.basename(os.path.dirname(manager.session_dir)) == "sessions"
            assert os.path.isdir(manager.session_dir)
        finally:
            manager.close_all_sessions()

    def test_custom_dir_delete_session_removes_db_file(self, sm_custom):
        """delete_session removes the .db file from the custom directory."""
        session_id = "custom-delete-me"
        sm_custom.get_session(session_id)
        db_path = os.path.join(sm_custom.session_dir, f"{session_id}.db")
        assert os.path.isfile(db_path)

        sm_custom.delete_session(session_id)
        assert not os.path.isfile(db_path)
        assert session_id not in sm_custom._sessions


# ===========================================================================
# TestSessionManagerPathManagerInjection
# ===========================================================================


class TestSessionManagerPathManagerInjection:
    def test_uses_explicit_path_manager_when_session_dir_missing(self, tmp_path):
        path_manager = DatusPathManager(tmp_path / "tenant_home", project_name="tenant")
        manager = SessionManager(path_manager=path_manager)
        try:
            assert manager.session_dir == str(path_manager.sessions_dir)
            assert path_manager.sessions_dir.exists()
        finally:
            manager.close_all_sessions()

    def test_uses_agent_config_path_manager_when_session_dir_missing(self, tmp_path):
        path_manager = DatusPathManager(tmp_path / "tenant_home", project_name="tenant")
        agent_config = SimpleNamespace(path_manager=path_manager)
        manager = SessionManager(agent_config=agent_config)
        try:
            assert manager.session_dir == str(path_manager.sessions_dir)
            assert path_manager.sessions_dir.exists()
        finally:
            manager.close_all_sessions()

    def test_blank_session_dir_falls_back_to_path_manager(self, tmp_path):
        path_manager = DatusPathManager(tmp_path / "tenant_home", project_name="tenant")
        manager = SessionManager(session_dir="   ", path_manager=path_manager)
        try:
            assert manager.session_dir == str(path_manager.sessions_dir)
        finally:
            manager.close_all_sessions()


# ===========================================================================
# TestGetSessionMessages (migrated from test_session_loader.py)
# ===========================================================================


class TestGetSessionMessages:
    """Tests for SessionManager.get_session_messages (read-only session loading)."""

    def test_invalid_session_id_path_traversal(self, sm):
        """Path traversal session_id is rejected."""
        messages = sm.get_session_messages("../../etc/passwd")
        assert isinstance(messages, list)
        assert len(messages) == 0

    def test_invalid_session_id_special_chars(self, sm):
        """Session IDs with special characters are rejected."""
        messages = sm.get_session_messages("session;DROP TABLE")
        assert isinstance(messages, list)
        assert len(messages) == 0

    def test_nonexistent_session(self, sm):
        """Nonexistent session returns empty list without error."""
        messages = sm.get_session_messages("nonexistent_session_99999")
        assert isinstance(messages, list)
        assert len(messages) == 0

    def test_load_session_roundtrip(self, sm):
        """Messages written to session DB can be read back by get_session_messages."""
        session_id = f"test_roundtrip_{uuid.uuid4().hex[:8]}"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")

        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))

            user_msg = {"role": "user", "content": "How many customers are there?"}
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, datetime('now'))",
                (session_id, json.dumps(user_msg)),
            )

            assistant_msg = {
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": json.dumps(
                            {
                                "sql": "SELECT COUNT(*) FROM customer",
                                "output": "There are 30000 customers.",
                            }
                        ),
                    }
                ],
            }
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) "
                "VALUES (?, ?, datetime('now', '+1 second'))",
                (session_id, json.dumps(assistant_msg)),
            )
            conn.commit()

        messages = sm.get_session_messages(session_id)
        assert len(messages) >= 1, "Should have at least one message"

        user_messages = [m for m in messages if m["role"] == "user"]
        assert len(user_messages) == 1
        assert user_messages[0]["content"] == "How many customers are there?"

        assistant_messages = [m for m in messages if m["role"] == "assistant"]
        assert len(assistant_messages) >= 1
        assert assistant_messages[0].get("sql") == "SELECT COUNT(*) FROM customer"
        assert assistant_messages[0]["content"] == "There are 30000 customers."

    def test_interleaved_function_call_outputs_pair_by_call_id(self, sm):
        """Parallel tool calls must be paired with their outputs via call_id on resume.

        Regression for a bug where two function_call messages emitted back-to-back
        (before any output) were paired with outputs by list order, causing the
        SUCCESS action for the first call to inherit the input of the second call.
        """
        session_id = f"test_pair_{uuid.uuid4().hex[:8]}"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")

        call_id_a = "toolu_call_a"
        call_id_b = "toolu_call_b"
        args_a = json.dumps({"type": "gen_sql_summary", "description": "archive sql"})
        args_b = json.dumps({"type": "gen_visual_report", "description": "archive report"})

        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            rows = [
                (
                    json.dumps({"role": "user", "content": "go"}),
                    "2025-01-01T00:00:00",
                ),
                (
                    json.dumps({"type": "function_call", "call_id": call_id_a, "name": "task", "arguments": args_a}),
                    "2025-01-01T00:00:01",
                ),
                (
                    json.dumps({"type": "function_call", "call_id": call_id_b, "name": "task", "arguments": args_b}),
                    "2025-01-01T00:00:02",
                ),
                (
                    json.dumps(
                        {
                            "type": "function_call_output",
                            "call_id": call_id_a,
                            "output": "{'success': 1, 'result': 'ok'}",
                        }
                    ),
                    "2025-01-01T00:00:03",
                ),
                (
                    json.dumps(
                        {
                            "type": "function_call_output",
                            "call_id": call_id_b,
                            "output": "{'success': 0, 'error': 'Max turns (70) exceeded'}",
                        }
                    ),
                    "2025-01-01T00:00:04",
                ),
            ]
            conn.executemany(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                [(session_id, data, ts) for data, ts in rows],
            )
            conn.commit()

        messages = sm.get_session_messages(session_id)
        assistant_groups = [m for m in messages if m["role"] == "assistant"]
        assert assistant_groups, "expected at least one assistant group"
        actions = assistant_groups[0].get("actions", [])

        success_by_call_id = {
            a.action_id.removeprefix("complete_"): a for a in actions if a.action_id.startswith("complete_")
        }
        assert call_id_a in success_by_call_id, "SUCCESS action for call A missing"
        assert call_id_b in success_by_call_id, "SUCCESS action for call B missing"

        # Each SUCCESS action must inherit the input of its own call_id, not the
        # most-recent PROCESSING action in insertion order.
        assert success_by_call_id[call_id_a].input["arguments"] == args_a
        assert success_by_call_id[call_id_b].input["arguments"] == args_b

    def test_anthropic_native_text_blocks_resume_show_content(self, sm):
        """Claude OAuth/native path persists assistant turns as ``type=text``.

        Regression: ``get_session_messages`` previously only matched
        ``type=output_text`` for assistant content. Anthropic-format text
        blocks were silently skipped, so resuming a Claude OAuth chat showed
        only the user's own messages — the assistant's reply was invisible.
        """
        session_id = f"test_anthropic_resume_{uuid.uuid4().hex[:8]}"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")

        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            user_msg = {"role": "user", "content": [{"type": "text", "text": "hi"}]}
            assistant_msg = {
                "role": "assistant",
                "content": [{"type": "text", "text": "Hi! 👋 Welcome to Datus."}],
            }
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                (session_id, json.dumps(user_msg), "2026-05-21T00:00:00"),
            )
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                (session_id, json.dumps(assistant_msg), "2026-05-21T00:00:01"),
            )
            conn.commit()

        messages = sm.get_session_messages(session_id)
        assistant_groups = [m for m in messages if m["role"] == "assistant"]
        assert assistant_groups, "Anthropic-format assistant turn missing from resume payload"
        assert assistant_groups[0]["content"] == "Hi! 👋 Welcome to Datus."

    def test_native_tool_use_and_result_resume(self, sm):
        """Claude-native ``tool_use`` blocks and their ``tool_result`` user reply
        are restored into the assistant group (not flushed as a user bubble).

        Covers the resume dispatch for ``tool_use`` inside assistant content and
        a ``tool_result``-only user message paired back to its in-flight call.
        """
        session_id = f"test_native_tool_{uuid.uuid4().hex[:8]}"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")

        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            rows = [
                (
                    json.dumps({"role": "user", "content": [{"type": "text", "text": "count rows"}]}),
                    "2026-05-21T00:00:00",
                ),
                (
                    json.dumps(
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": "Let me query."},
                                {
                                    "type": "tool_use",
                                    "id": "toolu_1",
                                    "name": "execute_sql",
                                    "input": {"sql": "SELECT COUNT(*) FROM t"},
                                },
                            ],
                        }
                    ),
                    "2026-05-21T00:00:01",
                ),
                (
                    json.dumps(
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "toolu_1",
                                    "content": [{"type": "text", "text": "{'rows': 30000}"}],
                                }
                            ],
                        }
                    ),
                    "2026-05-21T00:00:02",
                ),
                (
                    json.dumps({"role": "assistant", "content": [{"type": "text", "text": "There are 30000 rows."}]}),
                    "2026-05-21T00:00:03",
                ),
            ]
            conn.executemany(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                [(session_id, data, ts) for data, ts in rows],
            )
            conn.commit()

        messages = sm.get_session_messages(session_id)

        # The tool_result-only user message must NOT surface as a user bubble.
        user_messages = [m for m in messages if m["role"] == "user"]
        assert len(user_messages) == 1
        assert user_messages[0]["content"] == "count rows"

        assistant_groups = [m for m in messages if m["role"] == "assistant"]
        assert assistant_groups
        actions = assistant_groups[0].get("actions", [])
        # A PROCESSING tool_use action and its paired SUCCESS result.
        tool_call = next(a for a in actions if a.action_id == "toolu_1")
        assert tool_call.action_type == "execute_sql"
        complete = next(a for a in actions if a.action_id == "complete_toolu_1")
        assert complete.status == ActionStatus.SUCCESS
        assert complete.output == {"rows": 30000}

    def test_native_max_turn_seal_does_not_hide_last_assistant_text(self, sm):
        """The replay-only max-turn seal follows tool_result in SQLite, but
        history rendering must keep the model's preceding complete text."""
        session_id = f"test_native_max_turn_{uuid.uuid4().hex[:8]}"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")
        full_text = "First fragment. Second fragment."

        rows = [
            ({"role": "user", "content": [{"type": "text", "text": "probe"}]}, "2026-05-21T00:00:00"),
            (
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": full_text},
                        {"type": "tool_use", "id": "toolu_last", "name": "read_query", "input": {}},
                    ],
                },
                "2026-05-21T00:00:01",
            ),
            (
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "toolu_last", "content": "result"}],
                },
                "2026-05-21T00:00:02",
            ),
            (
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "[Agent stopped after reaching max_turns=1; work may remain incomplete.]",
                        }
                    ],
                },
                "2026-05-21T00:00:03",
            ),
        ]
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            conn.executemany(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                [(session_id, json.dumps(data), timestamp) for data, timestamp in rows],
            )
            conn.commit()

        assistant = next(message for message in sm.get_session_messages(session_id) if message["role"] == "assistant")
        assert assistant["content"] == full_text
        assert "max_turns" not in assistant["content"]

    def test_native_resume_joins_all_text_blocks_from_last_assistant_message(self, sm):
        """Anthropic may interleave multiple text blocks with tool_use blocks;
        resume must reconstruct the entire assistant message, not its last block."""
        import asyncio

        session_id = f"test_native_multi_text_{uuid.uuid4().hex[:8]}"
        session = sm.get_session(session_id)
        asyncio.run(
            session.add_items(
                [
                    {"role": "user", "content": [{"type": "text", "text": "probe"}]},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "First fragment."},
                            {"type": "tool_use", "id": "toolu_multi", "name": "read_query", "input": {}},
                            {"type": "text", "text": "Second fragment."},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": "toolu_multi", "content": "result"}],
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": "[Agent stopped after reaching max_turns=1; work may remain incomplete.]",
                            }
                        ],
                    },
                ]
            )
        )

        assistant = next(message for message in sm.get_session_messages(session_id) if message["role"] == "assistant")
        assert assistant["content"] == "First fragment.\nSecond fragment."

    def test_native_server_web_tool_result_resume(self, sm):
        """A ``server_tool_use`` block plus inline ``web_search_tool_result`` in
        the same assistant message restore a tool call and its result."""
        session_id = f"test_native_web_{uuid.uuid4().hex[:8]}"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")

        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            assistant_msg = {
                "role": "assistant",
                "content": [
                    {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"query": "datus"}},
                    {
                        "type": "web_search_tool_result",
                        "tool_use_id": "srv_1",
                        "content": [{"type": "text", "text": "search hits"}],
                    },
                    {"type": "text", "text": "Found it."},
                ],
            }
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                (
                    session_id,
                    json.dumps({"role": "user", "content": [{"type": "text", "text": "search"}]}),
                    "2026-05-21T00:00:00",
                ),
            )
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                (session_id, json.dumps(assistant_msg), "2026-05-21T00:00:01"),
            )
            conn.commit()

        messages = sm.get_session_messages(session_id)
        assistant_groups = [m for m in messages if m["role"] == "assistant"]
        assert assistant_groups
        actions = assistant_groups[0].get("actions", [])
        srv_call = next(a for a in actions if a.action_id == "srv_1")
        assert srv_call.action_type == "web_search"
        assert any(a.action_id == "complete_srv_1" and a.status == ActionStatus.SUCCESS for a in actions)


class TestNativeToolHelpers:
    """Direct unit tests for SessionManager native-tool restore helpers."""

    def test_restore_native_tool_call_builds_processing_action(self, sm):
        actions: list = []
        progress: list = []
        sm._restore_native_tool_call(
            {"id": "t1", "name": "execute_sql", "input": {"sql": "SELECT 1"}},
            actions,
            progress,
            "2026-05-21T00:00:00",
        )
        assert len(actions) == 1
        assert actions[0].action_id == "t1"
        assert actions[0].status == ActionStatus.PROCESSING
        assert actions[0].input["arguments"] == json.dumps({"sql": "SELECT 1"}, ensure_ascii=False)
        assert progress and progress[0].startswith("✓ Tool call: execute_sql")

    def test_restore_native_tool_call_unserializable_input_defaults_to_empty(self, sm):
        """A tool input that json.dumps cannot serialize falls back to ``"{}"``
        instead of crashing the resume."""

        class _Unserializable:
            pass

        actions: list = []
        sm._restore_native_tool_call(
            {"id": "t1", "name": "fetch", "input": {"bad": _Unserializable()}},
            actions,
            [],
            None,
        )
        assert actions[0].input["arguments"] == "{}"

    def test_restore_native_tool_call_string_input_and_defaults(self, sm):
        """A pre-serialized string input is kept verbatim; missing id/created_at
        fall back to a generated uuid and now()."""
        actions: list = []
        sm._restore_native_tool_call({"input": "raw-args"}, actions, [], None)
        assert actions[0].action_type == "unknown"
        assert actions[0].input["arguments"] == "raw-args"
        assert actions[0].action_id  # generated uuid

    def test_attach_native_tool_result_pairs_by_id(self, sm):
        actions: list = []
        sm._restore_native_tool_call({"id": "t1", "name": "fetch", "input": {}}, actions, [], None)
        sm._attach_native_tool_result(actions, "t1", [{"type": "text", "text": "{'k': 1}"}], None)
        complete = actions[-1]
        assert complete.action_id == "complete_t1"
        assert complete.status == ActionStatus.SUCCESS
        assert complete.output == {"k": 1}

    def test_attach_native_tool_result_falls_back_to_recent_when_no_id(self, sm):
        actions: list = []
        sm._restore_native_tool_call({"id": "t1", "name": "fetch", "input": {}}, actions, [], None)
        sm._attach_native_tool_result(actions, None, "plain string result", None)
        complete = actions[-1]
        assert complete.action_id == "complete_t1"
        assert complete.output == {"result": "plain string result"}

    def test_attach_native_tool_result_noop_without_actions(self, sm):
        actions: list = []
        sm._attach_native_tool_result(actions, "t1", "x", None)
        assert actions == []

    def test_attach_native_tool_result_noop_when_no_match(self, sm):
        """An id with no matching PROCESSING action appends nothing."""
        actions: list = []
        sm._restore_native_tool_call({"id": "t1", "name": "fetch", "input": {}}, actions, [], None)
        sm._attach_native_tool_result(actions, "nonexistent", "x", None)
        assert len(actions) == 1  # only the original tool_use

    def test_attach_native_tool_result_serializes_dict_content(self, sm):
        """Non-list, non-str content is JSON-dumped before parsing."""
        actions: list = []
        sm._restore_native_tool_call({"id": "t1", "name": "fetch", "input": {}}, actions, [], None)
        sm._attach_native_tool_result(actions, "t1", {"nested": "value"}, None)
        assert actions[-1].output == {"nested": "value"}


# ===========================================================================
# TestParseOutputFromAction (migrated from test_session_loader.py)
# ===========================================================================


class TestParseOutputFromAction:
    """Tests for SessionManager._parse_final_output."""

    def test_parse_final_output_with_sql(self):
        """_parse_final_output extracts SQL from assistant action messages."""
        action = ActionHistory(
            action_id="test1",
            role=ActionRole.ASSISTANT,
            messages=json.dumps({"sql": "SELECT * FROM t", "output": "3 rows"}),
            action_type="chat_response",
            status=ActionStatus.SUCCESS,
        )
        group = {"role": "assistant", "content": "", "timestamp": "2025-01-01"}

        result = SessionManager._parse_final_output([action], group)

        assert isinstance(result, ActionHistory)
        assert result.role == ActionRole.ASSISTANT
        assert result.status == ActionStatus.SUCCESS
        assert group["sql"] == "SELECT * FROM t"
        assert group["content"] == "3 rows"

    def test_parse_final_output_non_json_sets_content(self):
        """_parse_final_output sets content to raw text for non-JSON messages."""
        action = ActionHistory(
            action_id="test2",
            role=ActionRole.ASSISTANT,
            messages="Just a plain text response",
            action_type="chat_response",
            status=ActionStatus.SUCCESS,
        )
        group = {"role": "assistant", "content": ""}

        result = SessionManager._parse_final_output([action], group)
        assert result is None
        assert group["content"] == "Just a plain text response"

    def test_parse_final_output_tool_role_only_returns_none(self):
        """_parse_final_output returns None when only non-assistant actions exist."""
        action = ActionHistory(
            action_id="test3",
            role=ActionRole.TOOL,
            messages="tool output",
            action_type="read_query",
            status=ActionStatus.SUCCESS,
        )
        group = {"role": "assistant", "content": ""}

        result = SessionManager._parse_final_output([action], group)
        assert result is None
        assert group["content"] == ""

    def test_parse_final_output_finds_last_assistant(self):
        """_parse_final_output searches backwards for the last assistant action."""
        assistant_action = ActionHistory(
            action_id="a1",
            role=ActionRole.ASSISTANT,
            messages=json.dumps({"sql": "SELECT 1", "output": "result"}),
            action_type="thinking",
            status=ActionStatus.SUCCESS,
        )
        tool_action = ActionHistory(
            action_id="a2",
            role=ActionRole.TOOL,
            messages="tool output",
            action_type="read_query",
            status=ActionStatus.SUCCESS,
        )
        group = {"role": "assistant", "content": ""}

        # Tool action is last, but assistant action should be found
        result = SessionManager._parse_final_output([assistant_action, tool_action], group)
        assert isinstance(result, ActionHistory)
        assert group["sql"] == "SELECT 1"
        assert group["content"] == "result"

    def test_parse_final_output_empty_list(self):
        """_parse_final_output returns None for empty action list."""
        group = {"role": "assistant", "content": ""}

        result = SessionManager._parse_final_output([], group)
        assert result is None
        assert group["content"] == ""

    def test_parse_final_output_markdown_content(self):
        """_parse_final_output preserves markdown text as content for chat agents."""
        markdown = "## Analysis\n\nHere are the key findings:\n\n| Col | Val |\n|-----|-----|\n| A | 1 |"
        action = ActionHistory(
            action_id="md1",
            role=ActionRole.ASSISTANT,
            messages=markdown,
            action_type="thinking",
            status=ActionStatus.SUCCESS,
        )
        group = {"role": "assistant", "content": ""}

        result = SessionManager._parse_final_output([action], group)
        assert result is None
        assert group["content"] == markdown


# ===========================================================================
# TestSessionManagerScope
# ===========================================================================


class TestSessionManagerScope:
    """Tests for SessionManager scope parameter (session directory isolation)."""

    def test_no_scope_uses_session_dir_directly(self, tmp_path):
        """Not passing scope results in session_dir used directly (no subdirectory)."""
        base_dir = str(tmp_path / "sessions")
        manager = SessionManager(session_dir=base_dir)
        try:
            assert manager.session_dir == base_dir
            assert os.path.isdir(manager.session_dir)
        finally:
            manager.close_all_sessions()

    def test_explicit_scope(self, tmp_path):
        """Passing scope='myproj' results in session_dir ending with /myproj."""
        manager = SessionManager(session_dir=str(tmp_path / "sessions"), scope="myproj")
        try:
            assert manager.session_dir.endswith(os.sep + "myproj")
            assert os.path.isdir(manager.session_dir)
        finally:
            manager.close_all_sessions()

    def test_scope_none_uses_session_dir_directly(self, tmp_path):
        """Passing scope=None explicitly uses session_dir directly (no subdirectory)."""
        base_dir = str(tmp_path / "sessions")
        manager = SessionManager(session_dir=base_dir, scope=None)
        try:
            assert manager.session_dir == base_dir
        finally:
            manager.close_all_sessions()

    def test_scope_empty_string_uses_session_dir_directly(self, tmp_path):
        """Passing scope='' uses session_dir directly (no subdirectory)."""
        base_dir = str(tmp_path / "sessions")
        manager = SessionManager(session_dir=base_dir, scope="")
        try:
            assert manager.session_dir == base_dir
        finally:
            manager.close_all_sessions()


_TURN_USAGE_DDL = (
    "CREATE TABLE IF NOT EXISTS turn_usage ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "session_id TEXT NOT NULL, "
    "branch_id TEXT, "
    "user_turn_number INTEGER NOT NULL, "
    "requests INTEGER DEFAULT 0, "
    "input_tokens INTEGER DEFAULT 0, "
    "output_tokens INTEGER DEFAULT 0, "
    "total_tokens INTEGER DEFAULT 0, "
    "input_tokens_details TEXT, "
    "output_tokens_details TEXT, "
    "created_at TEXT)"
)


class TestGetDetailedUsage:
    """Tests for SessionManager.get_detailed_usage()."""

    def test_nonexistent_session_returns_empty(self, sm):
        result = sm.get_detailed_usage("nonexistent-session-id")
        assert result["total"]["input_tokens"] == 0
        assert result["total"]["output_tokens"] == 0
        assert result["turns"] == []
        assert result["turn_count"] == 0

    def test_no_turn_usage_table(self, sm):
        """Session DB exists but has no turn_usage table."""
        session_id = "no-usage-table"
        sm.get_session(session_id)
        result = sm.get_detailed_usage(session_id)
        assert result["turn_count"] == 0
        assert result["turns"] == []

    def test_single_turn(self, sm):
        session_id = "single-turn"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute(_TURN_USAGE_DDL)
            conn.execute(
                "INSERT INTO turn_usage (session_id, user_turn_number, requests, input_tokens, "
                "output_tokens, total_tokens, input_tokens_details, output_tokens_details) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    1,
                    2,
                    1000,
                    200,
                    1200,
                    '{"cached_tokens": 500, "cache_write_tokens": 125}',
                    '{"reasoning_tokens": 10}',
                ),
            )
            conn.commit()

        result = sm.get_detailed_usage(session_id)
        assert result["turn_count"] == 1
        assert result["total"]["input_tokens"] == 1000
        assert result["total"]["output_tokens"] == 200
        assert result["total"]["total_tokens"] == 1200
        assert result["total"]["cached_tokens"] == 500
        assert result["total"]["cache_write_tokens"] == 125
        assert result["total"]["requests"] == 2
        assert len(result["turns"]) == 1
        assert result["turns"][0]["input_tokens_details"] == {
            "cached_tokens": 500,
            "cache_write_tokens": 125,
        }
        assert result["turns"][0]["output_tokens_details"] == {"reasoning_tokens": 10}

    def test_multiple_turns_aggregated(self, sm):
        session_id = "multi-turn"
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute(_TURN_USAGE_DDL)
            for turn in range(1, 4):
                conn.execute(
                    "INSERT INTO turn_usage (session_id, user_turn_number, requests, input_tokens, "
                    "output_tokens, total_tokens, input_tokens_details) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (session_id, turn, 1, 100 * turn, 50 * turn, 150 * turn, '{"cached_tokens": 30}'),
                )
            conn.commit()

        result = sm.get_detailed_usage(session_id)
        assert result["turn_count"] == 3
        assert result["total"]["input_tokens"] == 600  # 100+200+300
        assert result["total"]["output_tokens"] == 300  # 50+100+150
        assert result["total"]["total_tokens"] == 900  # 150+300+450
        assert result["total"]["cached_tokens"] == 90  # 30*3
        assert len(result["turns"]) == 3
        assert result["turns"][0]["turn_number"] == 1
        assert result["turns"][2]["turn_number"] == 3

    def test_scope_whitespace_only_uses_session_dir_directly(self, tmp_path):
        """Passing scope='  ' (whitespace only) uses session_dir directly (no subdirectory)."""
        base_dir = str(tmp_path / "sessions")
        manager = SessionManager(session_dir=base_dir, scope="   ")
        try:
            assert manager.session_dir == base_dir
        finally:
            manager.close_all_sessions()

    @pytest.mark.parametrize("bad_scope", ["../etc", "my proj", "a/b", "scope@1", "a.b", "scope!"])
    def test_invalid_scope_raises_datus_exception(self, tmp_path, bad_scope):
        """Scope values with special characters raise DatusException."""
        with pytest.raises(DatusException, match="Invalid scope"):
            SessionManager(session_dir=str(tmp_path / "sessions"), scope=bad_scope)

    def test_scope_allows_alphanumeric_hyphen_underscore(self, tmp_path):
        """Scope values with alphanumerics, hyphens, and underscores are accepted."""
        for valid_scope in ["default", "my-project", "project_123", "ABC", "a1-b2_c3"]:
            manager = SessionManager(session_dir=str(tmp_path / "sessions"), scope=valid_scope)
            try:
                assert manager.session_dir.endswith(os.sep + valid_scope)
            finally:
                manager.close_all_sessions()

    def test_different_scopes_are_isolated(self, tmp_path):
        """Sessions in different scopes do not see each other via list_sessions."""
        base_dir = str(tmp_path / "sessions")
        manager_a = SessionManager(session_dir=base_dir, scope="project-a")
        manager_b = SessionManager(session_dir=base_dir, scope="project-b")

        try:
            manager_a.get_session("session-alpha")
            manager_b.get_session("session-beta")

            sessions_a = manager_a.list_sessions()
            sessions_b = manager_b.list_sessions()

            assert "session-alpha" in sessions_a
            assert "session-beta" not in sessions_a
            assert "session-beta" in sessions_b
            assert "session-alpha" not in sessions_b
        finally:
            manager_a.close_all_sessions()
            manager_b.close_all_sessions()

    def test_scope_creates_subdirectory(self, tmp_path):
        """Scope creates a subdirectory under the base session_dir."""
        base_dir = str(tmp_path / "sessions")
        manager = SessionManager(session_dir=base_dir, scope="myproj")
        try:
            expected = os.path.join(base_dir, "myproj")
            assert manager.session_dir == expected
            assert os.path.isdir(expected)
        finally:
            manager.close_all_sessions()

    def test_no_scope_stores_sessions_in_base_dir(self, tmp_path):
        """Without scope, sessions are stored directly in the base session_dir (backward compatible)."""
        base_dir = tmp_path / "sessions"
        base_dir.mkdir(parents=True, exist_ok=True)

        # Create a legacy .db file directly in base_dir
        legacy_db = base_dir / "legacy-session.db"
        legacy_db.write_text("legacy")

        manager = SessionManager(session_dir=str(base_dir))
        try:
            # session_dir should be the base_dir itself, not a subdirectory
            assert manager.session_dir == str(base_dir)
            # Legacy file should still be accessible
            assert legacy_db.exists()
            # list_sessions should find the legacy file
            sessions = manager.list_sessions()
            assert "legacy-session" in sessions
        finally:
            manager.close_all_sessions()


# ---------------------------------------------------------------------------
# Tests: copy_session
# ---------------------------------------------------------------------------


class TestCopySession:
    """Tests for SessionManager.copy_session with real SQLite data."""

    def _setup_source_session(self, sm, session_id, messages):
        """Create a source session and populate it with messages."""
        sm.get_session(session_id)
        db_path = os.path.join(sm.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (session_id,))
            for idx, msg in enumerate(messages):
                created_at = msg.get("created_at", f"2025-01-01T00:00:{idx:02d}")
                msg_copy = {k: v for k, v in msg.items() if k != "created_at"}
                conn.execute(
                    "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                    (session_id, json.dumps(msg_copy), created_at),
                )
            conn.commit()

    def test_copy_session_changes_prefix(self, sm):
        """Copied session_id uses target_node_name prefix, not the source prefix."""
        source_id = "chat_session_abc12345"
        self._setup_source_session(
            sm,
            source_id,
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there"},
            ],
        )

        new_id = sm.copy_session(source_id, "gen_sql")

        assert new_id.startswith("gen_sql_session_")
        assert new_id != source_id

    def test_copy_session_releases_its_schema_session(self, sm):
        """Only the cached copy keeps a reference to the new file; the schema helper is closed."""
        source_id = "chat_session_abc12345"
        self._setup_source_session(sm, source_id, [{"role": "user", "content": "Hello"}])

        new_id = sm.copy_session(source_id, "gen_sql")

        new_path = Path(sm.session_dir, f"{new_id}.db").resolve()
        assert AdvancedSQLiteSession._file_lock_counts[new_path] == 1
        sm.close_all_sessions()
        assert new_path not in AdvancedSQLiteSession._file_lock_counts

    def test_copy_session_preserves_all_messages(self, sm):
        """All messages from the source session are copied to the new session."""
        source_id = "chat_session_copy1"
        self._setup_source_session(
            sm,
            source_id,
            [
                {"role": "user", "content": "Q1", "created_at": "2025-01-01T00:00:00"},
                {"role": "assistant", "content": "A1", "created_at": "2025-01-01T00:00:01"},
                {"role": "user", "content": "Q2", "created_at": "2025-01-01T00:00:02"},
                {"role": "assistant", "content": "A2", "created_at": "2025-01-01T00:00:03"},
            ],
        )

        new_id = sm.copy_session(source_id, "gen_visual_report")

        msgs = _read_messages(sm.session_dir, new_id)
        assert len(msgs) == 4
        assert msgs[0]["content"] == "Q1"
        assert msgs[1]["content"] == "A1"
        assert msgs[2]["content"] == "Q2"
        assert msgs[3]["content"] == "A2"

    def test_copy_session_new_db_file_created(self, sm):
        """A separate .db file is created for the new session."""
        source_id = "chat_session_dbcheck"
        self._setup_source_session(sm, source_id, [{"role": "user", "content": "test"}])

        new_id = sm.copy_session(source_id, "explore")

        new_db = os.path.join(sm.session_dir, f"{new_id}.db")
        assert os.path.exists(new_db)
        # Source DB should still exist untouched
        source_db = os.path.join(sm.session_dir, f"{source_id}.db")
        assert os.path.exists(source_db)

    def test_copy_session_cached(self, sm):
        """The new session should be cached in SessionManager._sessions."""
        source_id = "chat_session_cached"
        self._setup_source_session(sm, source_id, [{"role": "user", "content": "test"}])

        new_id = sm.copy_session(source_id, "gen_sql")

        assert new_id in sm._sessions

    def test_copy_nonexistent_source_returns_fresh_id(self, sm):
        """When source DB doesn't exist, return a fresh session_id (no crash)."""
        new_id = sm.copy_session("nonexistent_session_xxx", "gen_sql")

        assert new_id.startswith("gen_sql_session_")
        # No DB file should be created since there was nothing to copy
        new_db = os.path.join(sm.session_dir, f"{new_id}.db")
        assert not os.path.exists(new_db)

    def test_copy_session_copies_turn_usage(self, sm):
        """turn_usage rows are also copied to the new session."""
        source_id = "chat_session_usage"
        # Create session via get_session so the DB file exists with base tables
        sm.get_session(source_id)
        db_path = os.path.join(sm.session_dir, f"{source_id}.db")

        # Populate messages and turn_usage directly
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)", (source_id,))
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) VALUES (?, ?, ?)",
                (source_id, json.dumps({"role": "user", "content": "test"}), "2025-01-01T00:00:00"),
            )
            # turn_usage may or may not already exist; create if missing
            conn.execute(
                "CREATE TABLE IF NOT EXISTS turn_usage ("
                "session_id TEXT NOT NULL, branch_id TEXT NOT NULL DEFAULT 'main', "
                "user_turn_number INTEGER NOT NULL, requests INTEGER DEFAULT 0, "
                "input_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0, "
                "total_tokens INTEGER DEFAULT 0, input_tokens_details TEXT, "
                "output_tokens_details TEXT, created_at TEXT)"
            )
            conn.execute(
                "INSERT INTO turn_usage "
                "(session_id, branch_id, user_turn_number, requests, input_tokens, "
                "output_tokens, total_tokens, input_tokens_details, output_tokens_details, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (source_id, "main", 1, 2, 100, 50, 150, "{}", "{}", "2025-01-01T00:00:00"),
            )
            conn.commit()

        # Verify source turn_usage exists before copy
        with sqlite3.connect(db_path) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM turn_usage WHERE session_id = ?", (source_id,))
            assert cursor.fetchone()[0] == 1

        new_id = sm.copy_session(source_id, "gen_sql")

        # Verify turn_usage was copied
        new_db = os.path.join(sm.session_dir, f"{new_id}.db")
        with sqlite3.connect(new_db) as conn:
            cursor = conn.execute("SELECT session_id, total_tokens FROM turn_usage WHERE session_id = ?", (new_id,))
            rows = cursor.fetchall()
        assert len(rows) == 1
        assert rows[0][0] == new_id
        assert rows[0][1] == 150

    def test_copy_session_get_items_returns_copied_messages(self, sm):
        """Copied session must return history via AdvancedSQLiteSession.get_items().

        Regression for the bug where switching agents printed
        "Copied session ... (N messages, ...)" but the new agent's LLM call
        did not include the history.  AdvancedSQLiteSession.get_items() joins
        agent_messages with message_structure, so copy_session must preserve
        message_structure rows and agent_messages.id references.
        """
        import asyncio

        source_id = "chat_session_items"
        # Populate via AdvancedSQLiteSession.add_items so message_structure is
        # created by the SDK exactly as in production.
        source_db = os.path.join(sm.session_dir, f"{source_id}.db")
        source = AdvancedSQLiteSession(session_id=source_id, db_path=source_db, create_tables=True)
        items = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
        ]
        asyncio.run(source.add_items(items))

        new_id = sm.copy_session(source_id, "gen_sql")

        # Open via the SDK class to exercise the real read path.
        new_db = os.path.join(sm.session_dir, f"{new_id}.db")
        new_session = AdvancedSQLiteSession(session_id=new_id, db_path=new_db, create_tables=True)
        read_items = asyncio.run(new_session.get_items())
        assert len(read_items) == 4
        assert [it.get("content") for it in read_items] == ["Q1", "A1", "Q2", "A2"]


class TestUserMessageContext:
    """save_user_message_context + get_session_messages @-context round-trip."""

    def _seed_turn(self, sm_custom, session_id, user_text="gen metrics from raw_customers"):
        import asyncio

        db_path = os.path.join(sm_custom.session_dir, f"{session_id}.db")
        session = AdvancedSQLiteSession(session_id=session_id, db_path=db_path, create_tables=True)
        asyncio.run(
            session.add_items(
                [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": "done"},
                ]
            )
        )

    def test_round_trip_attaches_at_context_to_user_bubble(self, sm_custom):
        session_id = "chat_session_atctx01"
        self._seed_turn(sm_custom, session_id)
        sm_custom.save_user_message_context(
            session_id,
            {"table_paths": ["default_catalog.sample_shop.raw_customers"], "metric_paths": ["m/gmv"]},
        )
        users = [m for m in sm_custom.get_session_messages(session_id) if m.get("role") == "user"]
        assert len(users) == 1
        assert users[0]["at_context"]["table_paths"] == ["default_catalog.sample_shop.raw_customers"]
        assert users[0]["at_context"]["metric_paths"] == ["m/gmv"]

    def test_no_context_leaves_user_bubble_without_at_context(self, sm_custom):
        session_id = "chat_session_atctx02"
        self._seed_turn(sm_custom, session_id)
        # Empty context is a no-op — nothing persisted.
        sm_custom.save_user_message_context(session_id, {})
        users = [m for m in sm_custom.get_session_messages(session_id) if m.get("role") == "user"]
        assert len(users) == 1
        assert "at_context" not in users[0]

    def test_context_maps_to_correct_turn(self, sm_custom):
        """A second turn's context must not bleed onto the first turn's bubble."""
        import asyncio

        session_id = "chat_session_atctx03"
        db_path = os.path.join(sm_custom.session_dir, f"{session_id}.db")
        session = AdvancedSQLiteSession(session_id=session_id, db_path=db_path, create_tables=True)
        asyncio.run(
            session.add_items([{"role": "user", "content": "turn one"}, {"role": "assistant", "content": "a1"}])
        )
        # No context for turn 1.
        asyncio.run(
            session.add_items([{"role": "user", "content": "turn two"}, {"role": "assistant", "content": "a2"}])
        )
        sm_custom.save_user_message_context(session_id, {"table_paths": ["c.d.t2"]})

        users = [m for m in sm_custom.get_session_messages(session_id) if m.get("role") == "user"]
        assert len(users) == 2
        assert "at_context" not in users[0]
        assert users[1]["at_context"]["table_paths"] == ["c.d.t2"]

    def test_missing_side_table_is_graceful(self, sm_custom):
        """Sessions predating the feature (no side table) read back cleanly."""
        session_id = "chat_session_atctx04"
        self._seed_turn(sm_custom, session_id)
        users = [m for m in sm_custom.get_session_messages(session_id) if m.get("role") == "user"]
        assert len(users) == 1
        assert "at_context" not in users[0]

    def test_guard_skips_when_no_new_turn(self, sm_custom):
        """previous_turn_number == current max => run added no turn => no write."""
        session_id = "chat_session_atctx05"
        self._seed_turn(sm_custom, session_id)
        current = sm_custom.get_max_user_turn_number(session_id)
        assert current >= 1
        # Simulate a run that persisted no new user turn: guard must skip.
        sm_custom.save_user_message_context(session_id, {"table_paths": ["c.d.t"]}, previous_turn_number=current)
        users = [m for m in sm_custom.get_session_messages(session_id) if m.get("role") == "user"]
        assert "at_context" not in users[0]
        # A genuinely new turn (previous < max) writes.
        sm_custom.save_user_message_context(session_id, {"table_paths": ["c.d.t"]}, previous_turn_number=current - 1)
        users = [m for m in sm_custom.get_session_messages(session_id) if m.get("role") == "user"]
        assert users[0]["at_context"]["table_paths"] == ["c.d.t"]


# ---------------------------------------------------------------------------
# Module-level helpers: extract_agent_from_session_id, session_matches_agent
# ---------------------------------------------------------------------------


class TestExtractAgentFromSessionId:
    """Tests for extract_agent_from_session_id."""

    def test_chat_prefix(self):
        """Default chat-prefixed ids resolve to 'chat'."""
        assert extract_agent_from_session_id("chat_session_abc123") == "chat"

    def test_subagent_prefix(self):
        """Subagent-prefixed ids return the subagent name."""
        assert extract_agent_from_session_id("sample_agent_session_abc123") == "sample_agent"

    def test_multi_underscore_prefix(self):
        """Splits on the last '_session_' so underscores in the agent name survive."""
        assert extract_agent_from_session_id("my_custom_agent_session_x") == "my_custom_agent"

    def test_legacy_no_prefix_defaults_to_chat(self):
        """Session IDs without the _session_ delimiter fall back to chat."""
        assert extract_agent_from_session_id("legacy-session-id") == "chat"
        assert extract_agent_from_session_id("abc123") == "chat"


class TestSessionMatchesAgent:
    """Tests for session_matches_agent."""

    def test_chat_session_matches_none(self):
        """None agent selects the default chat agent."""
        assert session_matches_agent("chat_session_1", None) is True

    def test_chat_session_matches_chat_string(self):
        """Explicit 'chat' matches chat-prefixed sessions."""
        assert session_matches_agent("chat_session_1", "chat") is True

    def test_chat_session_matches_empty_string(self):
        """Empty-string agent_name is treated as the chat agent."""
        assert session_matches_agent("chat_session_1", "") is True

    def test_subagent_match(self):
        """Subagent session matches its own name."""
        assert session_matches_agent("sample_agent_session_1", "sample_agent") is True

    def test_subagent_does_not_match_chat(self):
        """Subagent session must not surface under the chat filter."""
        assert session_matches_agent("sample_agent_session_1", None) is False
        assert session_matches_agent("sample_agent_session_1", "chat") is False

    def test_chat_does_not_match_subagent(self):
        """Chat session must not surface under a subagent filter."""
        assert session_matches_agent("chat_session_1", "sample_agent") is False

    def test_legacy_session_matches_chat(self):
        """Legacy prefix-less sessions are visible to the chat agent."""
        assert session_matches_agent("legacy-id", None) is True
        assert session_matches_agent("legacy-id", "chat") is True
        assert session_matches_agent("legacy-id", "sample_agent") is False


# ===========================================================================
# TestSystemPromptSnapshot
# ===========================================================================


class TestSystemPromptSnapshot:
    """save/load/delete_system_prompt_snapshot: the frozen per-session prompt."""

    META = {"node_name": "chat", "prompt_version": "1.2", "model_name": "openai:gpt-4.1"}

    def _path(self, sm_custom, session_id):
        return os.path.join(sm_custom.session_dir, f"{session_id}.sysprompt.json")

    def test_round_trip_returns_prompt_and_meta(self, sm_custom):
        """A saved snapshot loads back with the exact prompt bytes and meta keys."""
        prompt = "SYSTEM PROMPT\nwith unicode — 中文 ✓"
        sm_custom.save_system_prompt_snapshot("chat_session_rt", prompt, dict(self.META))

        payload = sm_custom.load_system_prompt_snapshot("chat_session_rt")

        assert payload["prompt"] == prompt
        assert payload["schema_version"] == 1
        for key, value in self.META.items():
            assert payload[key] == value

    def test_load_missing_returns_none(self, sm_custom):
        """No snapshot file -> None (caller rebuilds)."""
        assert sm_custom.load_system_prompt_snapshot("chat_session_missing") is None

    def test_load_corrupt_json_returns_none(self, sm_custom):
        """A truncated/corrupt file -> None, never an exception."""
        path = self._path(sm_custom, "chat_session_corrupt")
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"schema_version": 1, "prompt": "trunc')

        assert sm_custom.load_system_prompt_snapshot("chat_session_corrupt") is None

    def test_load_schema_mismatch_returns_none(self, sm_custom):
        """A future schema version is not replayed by this build."""
        path = self._path(sm_custom, "chat_session_schema")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"schema_version": 99, "prompt": "p", **self.META}, f)

        assert sm_custom.load_system_prompt_snapshot("chat_session_schema") is None

    def test_load_non_string_prompt_returns_none(self, sm_custom):
        """A payload whose prompt is not a string is unusable -> None."""
        path = self._path(sm_custom, "chat_session_badprompt")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"schema_version": 1, "prompt": ["not", "a", "string"], **self.META}, f)

        assert sm_custom.load_system_prompt_snapshot("chat_session_badprompt") is None

    def test_save_overwrites_previous_snapshot(self, sm_custom):
        """A rebuild (stale meta) replaces the old snapshot in full."""
        sm_custom.save_system_prompt_snapshot("chat_session_ow", "OLD", dict(self.META))
        new_meta = {**self.META, "model_name": "anthropic:claude"}
        sm_custom.save_system_prompt_snapshot("chat_session_ow", "NEW", new_meta)

        payload = sm_custom.load_system_prompt_snapshot("chat_session_ow")
        assert payload["prompt"] == "NEW"
        assert payload["model_name"] == "anthropic:claude"

    def test_delete_removes_file_and_is_idempotent(self, sm_custom):
        """delete removes the file; deleting again is a silent no-op."""
        sm_custom.save_system_prompt_snapshot("chat_session_del", "P", dict(self.META))
        path = self._path(sm_custom, "chat_session_del")
        assert os.path.exists(path)

        sm_custom.delete_system_prompt_snapshot("chat_session_del")
        assert not os.path.exists(path)
        assert sm_custom.load_system_prompt_snapshot("chat_session_del") is None

        sm_custom.delete_system_prompt_snapshot("chat_session_del")
        assert not os.path.exists(path)

    def test_delete_session_drops_snapshot(self, sm_custom):
        """Deleting a session (CLI /clear, API delete) drops its frozen prompt too."""
        session_id = "chat_session_dropall"
        sm_custom.get_session(session_id)
        sm_custom.save_system_prompt_snapshot(session_id, "P", dict(self.META))

        sm_custom.delete_session(session_id)

        assert not os.path.exists(self._path(sm_custom, session_id))
        assert sm_custom.load_system_prompt_snapshot(session_id) is None

    def test_delete_session_drops_the_legacy_state_file(self, tmp_path):
        """A deleted conversation must not leave its plan-mode payload on disk.

        Sessions predating ``session_meta`` keep plan-mode state — including
        ``plan_file_path`` — in ``{project_data_dir}/state/{session_id}.json``,
        which lives outside ``session_dir`` and so needs deleting by name.
        """
        from datus.utils.path_manager import DatusPathManager

        pm = DatusPathManager(datus_home=tmp_path / "home", project_name="proj")
        manager = SessionManager(path_manager=pm)
        session_id = "chat_session_legacystate"
        manager.get_session(session_id)
        state_path = pm.agent_state_path(session_id)
        state_path.write_text(
            json.dumps({"plan_mode": {"plan_mode_active": True, "plan_file_path": "./.datus/plans/ab12.md"}}),
            encoding="utf-8",
        )

        manager.delete_session(session_id)

        assert not state_path.exists()
        manager.close_all_sessions()

    def test_clear_session_drops_snapshot(self, sm_custom):
        """Clearing history is a session rebuild: the frozen prompt must go."""
        session_id = "chat_session_clear"
        sm_custom.get_session(session_id)
        sm_custom.save_system_prompt_snapshot(session_id, "P", dict(self.META))

        sm_custom.clear_session(session_id)

        assert sm_custom.load_system_prompt_snapshot(session_id) is None

    def test_invalid_session_id_raises(self, sm_custom):
        """Path-unsafe session ids are rejected before touching the filesystem."""
        with pytest.raises(ValueError):
            sm_custom.save_system_prompt_snapshot("../escape", "P", dict(self.META))
        with pytest.raises(ValueError):
            sm_custom.load_system_prompt_snapshot("../escape")
        with pytest.raises(ValueError):
            sm_custom.delete_system_prompt_snapshot("../escape")

    def test_save_leaves_no_tmp_file(self, sm_custom):
        """The atomic write must not leave a .tmp behind on success."""
        sm_custom.save_system_prompt_snapshot("chat_session_tmp", "P", dict(self.META))
        leftovers = [f for f in os.listdir(sm_custom.session_dir) if f.endswith(".tmp")]
        assert leftovers == []


class TestContextStatePersistence:
    """save/load_context_state: the durable occupancy measurement."""

    def _enable_state_table(self, sm_custom, session_id):
        """Materialise ``session_meta`` through the public writer."""
        sm_custom.save_context_state(session_id, ContextState(500))

    def test_every_field_of_the_last_call_is_stored_and_rolled_back_together(self, sm_custom):
        session = sm_custom.get_session("state_round_trip")
        asyncio.run(session.add_items([{"role": "user", "content": "first"}]))
        checkpoint = sm_custom.checkpoint_turn("state_round_trip")
        measured = ContextState(142_986, 6_751, 50, "gpt-6.3-astra")
        sm_custom.save_context_state("state_round_trip", measured)
        assert sm_custom.load_context_state("state_round_trip") == measured

        sm_custom.rollback_turn("state_round_trip", checkpoint)
        assert sm_custom.load_context_state("state_round_trip") == ContextState()

    def test_a_bare_number_is_read_as_the_input_alone(self, sm_custom):
        """Sessions stored before the output was recorded keep their displayed occupancy."""
        sm_custom.get_session("state_bare")
        self._enable_state_table(sm_custom, "state_bare")
        sm_custom.save_session_meta("state_bare", SESSION_CONTEXT_USED_KEY, "142986")
        assert sm_custom.load_context_state("state_bare") == ContextState(142_986)

    def test_writing_a_state_never_creates_the_session_database(self, sm_custom):
        """No occupancy write may invent a session that ``list_sessions`` reports.

        ``sqlite3.connect`` creates a missing file, and session discovery is
        purely ``*.db`` filenames — so writing state for an absent session
        would conjure a session out of nothing.
        """
        sm_custom.save_context_state("state_ghost", ContextState(400))

        assert "state_ghost" not in sm_custom.list_sessions()
        assert not os.path.exists(os.path.join(sm_custom.session_dir, "state_ghost.db"))
        assert sm_custom.load_context_state("state_ghost") is None

    def test_clearing_an_unknown_session_creates_nothing(self, sm_custom):
        """``clear_session`` resets occupancy, which must stay a no-op here."""
        sm_custom.clear_session("state_absent")

        assert sm_custom.list_sessions() == []
        assert not os.path.exists(os.path.join(sm_custom.session_dir, "state_absent.db"))

    def test_a_rejected_write_is_logged_and_keeps_the_stored_state(self, sm_custom):
        """A failing write must not propagate through the callers' bookkeeping.

        ``AgenticNode.clear_session`` and the post-response persistence both
        call through here; a locked or read-only database is an operational
        condition, not a reason to abort the turn.
        """
        session_id = "state_rejected"
        sm_custom.get_session(session_id)
        self._enable_state_table(sm_custom, session_id)
        db_path = os.path.join(sm_custom.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "CREATE TRIGGER reject_state BEFORE INSERT ON session_meta "
                "BEGIN SELECT RAISE(ABORT, 'state rejected'); END"
            )

        sm_custom.save_context_state(session_id, ContextState(0))

        assert sm_custom.load_context_state(session_id) == ContextState(500)

    def test_clear_session_does_not_surface_a_rejected_state_write(self, sm_custom):
        """History clearing completes even when the occupancy reset fails."""
        session_id = "state_reject_clear"
        session = sm_custom.get_session(session_id)
        run_async(session.add_items([{"role": "user", "content": "hello"}]))
        self._enable_state_table(sm_custom, session_id)
        db_path = os.path.join(sm_custom.session_dir, f"{session_id}.db")
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "CREATE TRIGGER reject_state_clear BEFORE INSERT ON session_meta "
                "BEGIN SELECT RAISE(ABORT, 'state rejected'); END"
            )

        sm_custom.clear_session(session_id)

        assert _count_messages(sm_custom.session_dir, session_id) == 0


def test_get_session_messages_hides_the_mid_turn_resume_instruction(sm):
    """A mid-turn compaction closes the rewritten history with a synthetic
    ``[DATUS_COMPACT_RESUME]`` user message so the model keeps working. It is
    not something the user typed and must not render as a user bubble."""
    import asyncio

    from datus.agent.node.compact_prompts import build_mid_turn_resume_message

    session_id = f"test_resume_marker_{uuid.uuid4().hex[:8]}"
    session = sm.get_session(session_id)
    asyncio.run(
        session.add_items(
            [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "analyse refunds"}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "## Summary"}]},
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": build_mid_turn_resume_message()}],
                },
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "final answer"}]},
            ]
        )
    )

    messages = sm.get_session_messages(session_id)
    user_texts = [m["content"] for m in messages if m["role"] == "user"]
    assert user_texts == ["analyse refunds"]
    assert not any("DATUS_COMPACT_RESUME" in json.dumps(m, default=str) for m in messages)


class TestSessionTitleAcrossSessionRewrites:
    """The recorded title outlives a compact, follows a copy, and resets on ``/clear``.

    Listing a session shows its first user message. A major compact deletes the
    history that message lived in, so the title is recorded when it arrives and
    read back from ``session_meta``. Every path that builds a new session from
    an old one has to carry that row, or the bug reappears one step later.
    """

    def _compacted_session(self, sm, session_id, opening_message):
        """A session a major compact reduced to a single assistant recap."""
        import asyncio

        session = sm.get_session(session_id)
        asyncio.run(session.add_items([{"role": "user", "content": opening_message}]))
        asyncio.run(session.replace_items([{"role": "assistant", "content": "Recap of the conversation."}]))
        return session

    def test_clearing_history_lets_the_next_message_rename_the_session(self, sm_custom):
        """``/clear`` restarts the conversation, so the old opening no longer describes it."""
        import asyncio

        session_id = "chat_session_cleared"
        session = sm_custom.get_session(session_id)
        asyncio.run(session.add_items([{"role": "user", "content": "How many buses ran today?"}]))

        sm_custom.clear_session(session_id)
        asyncio.run(session.add_items([{"role": "user", "content": "Unrelated new topic"}]))

        assert sm_custom.get_session_info(session_id)["first_user_message"] == "Unrelated new topic"

    def test_copying_a_compacted_session_carries_its_title(self, sm_custom):
        """Switching node type copies a session whose user rows a compact removed."""
        source_id = "chat_session_tocopy"
        self._compacted_session(sm_custom, source_id, "How many buses ran today?")

        new_id = sm_custom.copy_session(source_id, "gen_sql")

        assert sm_custom.get_session_info(new_id)["first_user_message"] == "How many buses ran today?"

    def test_rewinding_a_compacted_session_carries_its_title(self, sm_custom):
        """A rewind keeps the conversation's opening turn, so it keeps its name."""
        source_id = "chat_session_torewind"
        self._compacted_session(sm_custom, source_id, "How many buses ran today?")

        new_id = sm_custom.rewind_session(source_id, up_to_user_turn=1)

        assert sm_custom.get_session_info(new_id)["first_user_message"] == "How many buses ran today?"

    def test_copying_a_session_that_never_recorded_a_title_still_works(self, sm_custom):
        """Sessions older than ``session_meta`` have no row to carry."""
        source_id = "chat_session_legacycopy"
        sm_custom.get_session(source_id)
        _insert_messages(sm_custom.session_dir, source_id, [{"role": "user", "content": "What is SQL?"}])

        new_id = sm_custom.copy_session(source_id, "gen_sql")

        assert sm_custom.get_session_info(new_id)["first_user_message"] == "What is SQL?"

    def test_a_derived_session_can_still_rewrite_its_history(self, sm_custom):
        """Whatever ``copy_session``/``rewind_session`` cache has to be a Datus session.

        Every compact path calls ``replace_items`` on the object ``get_session``
        hands back, and ``/clear`` calls ``forget_recorded_title``; neither
        exists on the SDK base class, so caching one turns the next compact
        after an agent switch or a rewind into an ``AttributeError``.
        """
        import asyncio

        source_id = "chat_session_derivedrewrite"
        session = sm_custom.get_session(source_id)
        asyncio.run(session.add_items([{"role": "user", "content": "How many buses ran today?"}]))

        for derived_id in (
            sm_custom.copy_session(source_id, "gen_sql"),
            sm_custom.rewind_session(source_id, up_to_user_turn=1),
        ):
            derived = sm_custom.get_session(derived_id)
            asyncio.run(derived.replace_items([{"role": "assistant", "content": "Recap."}]))
            assert asyncio.run(derived.get_items()) == [{"role": "assistant", "content": "Recap."}]
            derived.forget_recorded_title()


class TestDerivedSessionsDoNotInheritHistoryReadings:
    """A copy or a rewind produces different history, so readings of the old one stay behind.

    ``session_meta`` holds the durable title next to state that describes the
    exact history it was measured against. Only the title survives a rewrite,
    so only the title travels.
    """

    def _measured_session(self, sm, session_id):
        """A session with two turns, a recorded occupancy, and plan mode on."""
        import asyncio

        from datus.models.sqlite_session import SESSION_PLAN_MODE_KEY
        from datus.storage.session_state import PlanModeState

        session = sm.get_session(session_id)
        asyncio.run(
            session.add_items(
                [
                    {"role": "user", "content": "How many buses ran today?"},
                    {"role": "assistant", "content": "412."},
                ]
            )
        )
        sm.save_context_state(session_id, ContextState(190_000))
        sm.save_session_meta(
            session_id,
            SESSION_PLAN_MODE_KEY,
            PlanModeState(plan_mode_active=True, plan_file_path="./.datus/plans/ab12.md").to_json(),
        )
        return session

    @pytest.mark.parametrize("derive", ["copy", "rewind"])
    def test_a_derived_session_reports_an_unknown_occupancy(self, sm_custom, derive):
        """The reading describes the history the derivation just changed.

        Carrying it over makes the first turn of a two-message session compute a
        near-full window: the compaction gate fires a major pass immediately and
        the status bar shows a context that is not there.
        """
        source_id = "chat_session_measured_" + derive
        self._measured_session(sm_custom, source_id)

        if derive == "copy":
            new_id = sm_custom.copy_session(source_id, "gen_sql")
        else:
            new_id = sm_custom.rewind_session(source_id, up_to_user_turn=1)

        assert sm_custom.load_context_state(new_id) is None

    @pytest.mark.parametrize("derive", ["copy", "rewind"])
    def test_a_derived_session_does_not_start_in_plan_mode(self, sm_custom, derive):
        """Plan mode is a live toggle of the source session's user, not a property of its history."""
        from datus.models.sqlite_session import SESSION_PLAN_MODE_KEY

        source_id = "chat_session_planned_" + derive
        self._measured_session(sm_custom, source_id)

        if derive == "copy":
            new_id = sm_custom.copy_session(source_id, "gen_sql")
        else:
            new_id = sm_custom.rewind_session(source_id, up_to_user_turn=1)

        assert sm_custom.load_session_meta(new_id, SESSION_PLAN_MODE_KEY) is None

    @pytest.mark.parametrize("derive", ["copy", "rewind"])
    def test_a_derived_session_still_keeps_the_title(self, sm_custom, derive):
        """The one reading that outlives a rewrite still has to travel."""
        source_id = "chat_session_titled_" + derive
        self._measured_session(sm_custom, source_id)

        if derive == "copy":
            new_id = sm_custom.copy_session(source_id, "gen_sql")
        else:
            new_id = sm_custom.rewind_session(source_id, up_to_user_turn=1)

        assert sm_custom.get_session_info(new_id)["first_user_message"] == "How many buses ran today?"


@pytest.mark.asyncio
@pytest.mark.parametrize("completed", [False, True])
async def test_plan_review_snapshots_survive_history_without_entering_model_input(tmp_path, completed):
    manager = SessionManager(session_dir=str(tmp_path))
    sid = "review_history"
    session = manager.get_session(sid)
    items = [
        {"role": "user", "content": "Plan metrics"},
        {"type": "function_call", "call_id": "review", "name": "write_semantic_model_plan_file", "arguments": "{}"},
    ]
    if completed:
        items.append({"type": "function_call_output", "call_id": "review", "output": '{"success":1}'})
    await session.add_items(items)
    preview = {
        "filePath": ".datus/semantic-model-plans/a/semantic-model-plan.json",
        "oldText": "",
        "newText": "FROZEN_SNAPSHOT",
    }
    call = {
        "type": "call-tool",
        "payload": {
            "callToolId": "review",
            "toolName": "write_semantic_model_plan_file",
            "preview": preview,
            "proxied": True,
        },
    }
    manager.save_message_contents(sid, {"review": {"tool_call_id": "review", "parts": [call]}})
    assert manager.get_tool_call_contents(sid)["review"]["preview"] == preview
    assert "FROZEN_SNAPSHOT" not in str(await session.get_items())
    copied = manager.copy_session(sid, "semantic_modeling")
    assert manager.get_tool_call_contents(copied)["review"]["preview"] == preview
    await session.replace_items([{"role": "user", "content": "Compacted"}])
    assert manager.get_tool_call_contents(sid)["review"]["preview"] == preview
    assert "FROZEN_SNAPSHOT" not in str(await session.get_items())
