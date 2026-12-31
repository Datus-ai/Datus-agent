"""Tests for datus.api.services.chat_service — chat session management."""

import asyncio
import json
import os
from contextlib import AbstractContextManager
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from datus.api.services.action_sse_converter import action_to_sse_event
from datus.api.services.chat_service import (
    _DEFAULT_MAX_SESSION_PAGE_SIZE,
    _DEFAULT_SESSION_PAGE_SIZE,
    ChatService,
    _actions_to_payloads,
)
from datus.api.services.chat_task_manager import ChatTask, ChatTaskManager
from datus.models.session_manager import SessionManager
from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus
from datus.utils.exceptions import ErrorCode


def test_history_renders_deferred_completion_after_identical_compaction_summary():
    text = "The sales model already covers these metrics."
    actions = [
        ActionHistory(
            action_id=kind,
            action_type=kind,
            role=ActionRole.ASSISTANT,
            status=ActionStatus.SUCCESS,
            input={"_node_class": "semantic_modeling", "_defer_model_output": True},
            output=output,
        )
        for kind, output in [
            ("compact_summary", {"summary": text}),
            ("semantic_modeling_response", {"response": text, "success": True}),
        ]
    ]
    messages, _ = _actions_to_payloads(actions, 0)
    assert [part.payload for message in messages for part in message.content] == [
        {"content": text, "kind": "compact_summary", "summary_token": 0},
        {"content": text},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds", [0.0, 0.329, 2.5])
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("tool_name", ["execute_sql", "read_file"])
@pytest.mark.parametrize("failed", [False, True])
async def test_history_keeps_streamed_tool_duration_after_batch_persistence(
    tmp_path, seconds, native, tool_name, failed
):
    config = SimpleNamespace(session_dir=str(tmp_path))
    session_id = "chat_session_timing"
    storage = SessionManager(session_dir=str(tmp_path))
    session = storage.get_session(session_id)
    task = ChatTask(session_id=session_id, asyncio_task=MagicMock())
    task.previous_message_id = storage.get_max_message_id(session_id)
    manager = ChatTaskManager()
    started = datetime(2026, 1, 1)
    action = ActionHistory(
        action_id="complete_call_sql",
        role=ActionRole.TOOL,
        action_type=tool_name,
        input={"function_name": tool_name, "arguments": {}},
        output={"success": False, "error": "Database error", "result": None}
        if failed
        else {"success": True, "result": {"rows": 1}},
        status=ActionStatus.FAILED if failed else ActionStatus.SUCCESS,
        start_time=started,
        end_time=started + timedelta(seconds=seconds),
    )
    event = action_to_sse_event(action, 0, "tool-result")
    await manager._push_event(task, event)
    tool_items = (
        [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "call_sql", "name": tool_name, "input": {}}],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_sql", "content": "{}"}]},
        ]
        if native
        else [
            {"type": "function_call", "call_id": "call_sql", "name": tool_name, "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_sql", "output": "{}"},
        ]
    )
    await session.add_items(
        [
            {"role": "user", "content": "Run SQL"},
            *tool_items,
        ]
    )
    await manager._persist_message_contents(task, config, session_id, None)
    history = ChatService(config).get_history(session_id)
    assert history.success is True
    results = [part.payload for msg in history.data.messages for part in msg.content if part.type == "call-tool-result"]
    assert len(results) == 1
    assert results[0]["duration"] == event.data.payload.content[0].payload["duration"]
    assert results[0]["duration"] == seconds
    assert results[0] == event.data.payload.content[0].payload
    copied = storage.copy_session(session_id, "copied")
    copy_history = ChatService(config).get_history(copied)
    copy_results = [
        part.payload for msg in copy_history.data.messages for part in msg.content if part.type == "call-tool-result"
    ]
    assert copy_results[0]["duration"] == seconds

    # Display-only timings must never become part of the SDK's model input.
    assert await session.get_items() == [{"role": "user", "content": "Run SQL"}, *tool_items]


@pytest.fixture
def chat_svc(real_agent_config):
    """Create ChatService with real config for reuse."""
    return ChatService(
        agent_config=real_agent_config,
        task_manager=ChatTaskManager(),
        project_id="test-proj",
    )


class TestChatServiceInit:
    """Tests for ChatService initialization."""

    def test_init_with_real_config(self, chat_svc, real_agent_config):
        """ChatService initializes with real agent config and task manager."""
        assert chat_svc.agent_config is real_agent_config
        assert isinstance(chat_svc._task_manager, ChatTaskManager)

    def test_init_stores_properties(self, real_agent_config):
        """ChatService stores agent_config and task_manager."""
        tm = ChatTaskManager()
        svc = ChatService(agent_config=real_agent_config, task_manager=tm, project_id="p1")
        assert svc.agent_config is real_agent_config
        assert svc._task_manager is tm

    def test_init_sets_session_dir(self, chat_svc, real_agent_config):
        """ChatService sets _session_dir from agent_config."""
        assert chat_svc._session_dir == real_agent_config.session_dir


class TestChatServiceSessionExists:
    """Tests for session_exists."""

    def test_nonexistent_session_returns_false(self, chat_svc):
        """session_exists returns False for unknown session."""
        assert chat_svc.session_exists("nonexistent-session-id") is False

    def test_session_check_uses_session_manager(self, chat_svc):
        """session_exists delegates to SessionManager.session_exists."""
        # Multiple non-existent calls should all return False
        assert chat_svc.session_exists("fake-a") is False
        assert chat_svc.session_exists("fake-b") is False


class TestChatServiceListSessions:
    """Tests for list_sessions."""

    def test_list_sessions_empty(self, chat_svc):
        """list_sessions returns empty list when no sessions exist."""
        result = chat_svc.list_sessions()
        assert result.success is True
        assert result.data.sessions == []

    def test_list_sessions_returns_total_count(self, chat_svc):
        """list_sessions data includes total_count field."""
        result = chat_svc.list_sessions()
        assert result.data.total_count == 0

    def test_list_sessions_with_created_session(self, chat_svc):
        """list_sessions detects a session created via SessionManager."""
        sm = SessionManager(session_dir=chat_svc._session_dir)
        session = sm.create_session("test-list-session")
        session.add_items([{"role": "user", "content": "Hello"}])

        result = chat_svc.list_sessions()
        assert result.success is True
        assert result.data.total_count >= 1
        session_ids = [s.session_id for s in result.data.sessions]
        assert "test-list-session" in session_ids

    def test_list_sessions_filters_by_subagent_id(self, chat_svc):
        """subagent_id='sample_agent' keeps only sessions whose prefix matches."""
        sm = SessionManager(session_dir=chat_svc._session_dir)
        sm.create_session("chat_session_a")
        sm.create_session("sample_agent_session_a")
        sm.create_session("sample_agent_session_b")

        result = chat_svc.list_sessions(subagent_id="sample_agent")
        assert result.success is True
        session_ids = {s.session_id for s in result.data.sessions}
        assert session_ids == {"sample_agent_session_a", "sample_agent_session_b"}

    def test_list_sessions_filter_chat_includes_legacy(self, chat_svc):
        """subagent_id='chat' returns chat-prefixed and legacy (no-prefix) ids, but not subagents."""
        sm = SessionManager(session_dir=chat_svc._session_dir)
        sm.create_session("chat_session_a")
        sm.create_session("legacy-id-1")
        sm.create_session("sample_agent_session_a")

        result = chat_svc.list_sessions(subagent_id="chat")
        assert result.success is True
        session_ids = {s.session_id for s in result.data.sessions}
        assert session_ids == {"chat_session_a", "legacy-id-1"}

    def test_list_sessions_no_filter_returns_all(self, chat_svc):
        """subagent_id=None returns sessions for every agent."""
        sm = SessionManager(session_dir=chat_svc._session_dir)
        sm.create_session("chat_session_a")
        sm.create_session("sample_agent_session_a")

        result = chat_svc.list_sessions()
        assert result.success is True
        session_ids = {s.session_id for s in result.data.sessions}
        assert {"chat_session_a", "sample_agent_session_a"} <= session_ids

    def test_list_sessions_timestamps_use_iso_z_format(self, chat_svc):
        """created_at / last_updated must be ISO-8601 UTC with 'Z' suffix.

        Regression guard: previously these fields were emitted as bare SQLite
        ``YYYY-MM-DD HH:MM:SS`` strings (no timezone), so clients could not
        convert them to local time correctly.
        """
        import os
        import re
        import sqlite3
        from datetime import datetime

        # Build a session DB with explicit naive UTC timestamps in agent_sessions
        # and one user message, mirroring the schema OpenAI Agents SDK creates.
        session_id = "ts-format-session"
        db_path = os.path.join(chat_svc._session_dir, f"{session_id}.db")
        os.makedirs(chat_svc._session_dir, exist_ok=True)
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "CREATE TABLE agent_sessions ("
                "session_id TEXT PRIMARY KEY, "
                "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, "
                "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
            )
            conn.execute(
                "CREATE TABLE agent_messages ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "session_id TEXT NOT NULL, "
                "message_data TEXT NOT NULL, "
                "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
            )
            conn.execute(
                "INSERT INTO agent_sessions (session_id, created_at, updated_at) "
                "VALUES (?, '2026-04-30 12:34:56', '2026-04-30 12:35:10')",
                (session_id,),
            )
            conn.execute(
                "INSERT INTO agent_messages (session_id, message_data, created_at) "
                "VALUES (?, ?, '2026-04-30 12:34:56')",
                (session_id, '{"role": "user", "content": "Hi"}'),
            )

        result = chat_svc.list_sessions()
        target = next(s for s in result.data.sessions if s.session_id == session_id)

        assert target.created_at == "2026-04-30T12:34:56Z"
        assert target.last_updated == "2026-04-30T12:35:10Z"
        iso_z_pattern = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        assert iso_z_pattern.match(target.created_at), target.created_at
        assert iso_z_pattern.match(target.last_updated), target.last_updated
        # And they must round-trip through fromisoformat as aware UTC datetimes.
        from datetime import timezone

        parsed = datetime.fromisoformat(target.created_at.replace("Z", "+00:00"))
        assert parsed == datetime(2026, 4, 30, 12, 34, 56, tzinfo=timezone.utc)


class TestChatServiceListSessionsPagination:
    """offset/limit must slice *before* the expensive per-session get_session_info()
    call, so cost stops scaling with a user's total lifetime session count
    (regression test for the timeout reported in Datus-ai/Datus-agent#1222)."""

    @staticmethod
    def _fake_session_manager(ids):
        fake = MagicMock()

        def page(*, offset, limit, subagent_id):
            from datus.models.session_manager import session_matches_agent

            matching = [sid for sid in ids if subagent_id is None or session_matches_agent(sid, subagent_id)]
            return matching[offset : offset + limit], len(matching)

        fake.list_session_page.side_effect = page
        fake.get_session_info.side_effect = lambda sid, *, summary_only: {
            "exists": True,
            "created_at": "2026-01-01 00:00:00",
            "updated_at": "2026-01-01 00:00:00",
            "first_user_message": None,
            "message_count": 0,
            "total_tokens": 0,
        }
        return fake

    def test_uses_cheap_mtime_sort_instead_of_full_scan(self, chat_svc):
        """Ordering comes from the stat-based sort, not an eager per-file open."""
        fake = self._fake_session_manager([])
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            chat_svc.list_sessions()

        fake.list_session_page.assert_called_once_with(offset=0, limit=_DEFAULT_SESSION_PAGE_SIZE, subagent_id=None)

    def test_total_count_reflects_all_matching_sessions_not_just_the_page(self, chat_svc):
        ids = [f"session-{i}" for i in range(50)]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            result = chat_svc.list_sessions(offset=0, limit=5)

        assert result.success is True
        assert result.data.total_count == 50
        assert len(result.data.sessions) == 5

    def test_offset_and_limit_select_the_requested_page(self, chat_svc):
        ids = [f"session-{i}" for i in range(10)]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            result = chat_svc.list_sessions(offset=4, limit=3)

        assert [s.session_id for s in result.data.sessions] == ids[4:7]

    def test_only_the_requested_page_is_enriched(self, chat_svc):
        """The actual performance fix: get_session_info must not be called for
        sessions outside the page, however many the user has accumulated."""
        ids = [f"session-{i}" for i in range(300)]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            chat_svc.list_sessions(offset=0, limit=20)

        assert fake.get_session_info.call_count == 20

    def test_omitted_limit_still_honours_offset(self, chat_svc):
        """A page smaller than the default page size is returned whole."""
        ids = [f"session-{i}" for i in range(5)]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            result = chat_svc.list_sessions(offset=2)

        assert [s.session_id for s in result.data.sessions] == ids[2:]
        assert result.data.total_count == 5

    def test_omitted_limit_falls_back_to_finite_default_page_size(self, chat_svc):
        """Clients that omit ``limit`` are the ones that timed out in #1222, so
        the default path must be bounded too — not just the opt-in one."""
        ids = [f"session-{i}" for i in range(300)]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            result = chat_svc.list_sessions()

        assert len(result.data.sessions) == _DEFAULT_SESSION_PAGE_SIZE
        assert fake.get_session_info.call_count == _DEFAULT_SESSION_PAGE_SIZE
        assert result.data.total_count == 300

    def test_default_page_size_reads_from_api_config(self, chat_svc):
        chat_svc.agent_config.api_config = {"default_session_page_size": 7}
        ids = [f"session-{i}" for i in range(50)]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            result = chat_svc.list_sessions()

        assert [s.session_id for s in result.data.sessions] == ids[:7]
        assert fake.get_session_info.call_count == 7

    def test_explicit_limit_above_max_is_clamped(self, chat_svc):
        """An over-large explicit limit must not re-open the unbounded path."""
        ids = [f"session-{i}" for i in range(500)]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            result = chat_svc.list_sessions(limit=10_000)

        assert len(result.data.sessions) == _DEFAULT_MAX_SESSION_PAGE_SIZE
        assert fake.get_session_info.call_count == _DEFAULT_MAX_SESSION_PAGE_SIZE
        assert result.data.total_count == 500

    def test_max_page_size_reads_from_api_config(self, chat_svc):
        chat_svc.agent_config.api_config = {"max_session_page_size": 3}
        ids = [f"session-{i}" for i in range(50)]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            result = chat_svc.list_sessions(offset=1, limit=100)

        assert [s.session_id for s in result.data.sessions] == ids[1:4]

    def test_explicit_limit_below_max_is_honoured_verbatim(self, chat_svc):
        chat_svc.agent_config.api_config = {"max_session_page_size": 100}
        ids = [f"session-{i}" for i in range(50)]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            result = chat_svc.list_sessions(limit=4)

        assert len(result.data.sessions) == 4

    def test_configured_default_cannot_exceed_configured_max(self, chat_svc):
        """A misconfigured default larger than the max must not defeat the cap."""
        chat_svc.agent_config.api_config = {
            "default_session_page_size": 100,
            "max_session_page_size": 10,
        }
        ids = [f"session-{i}" for i in range(50)]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            result = chat_svc.list_sessions()

        assert len(result.data.sessions) == 10

    @pytest.mark.parametrize("bad_value", [0, -1, None, "abc", "", []])
    def test_junk_page_size_config_falls_back_to_shipped_defaults(self, chat_svc, bad_value):
        """Operator YAML is untrusted: junk must not yield an empty or reversed page."""
        chat_svc.agent_config.api_config = {
            "default_session_page_size": bad_value,
            "max_session_page_size": bad_value,
        }
        ids = [f"session-{i}" for i in range(300)]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            result = chat_svc.list_sessions()

        assert len(result.data.sessions) == _DEFAULT_SESSION_PAGE_SIZE

    def test_fractional_page_size_config_truncates_to_a_bounded_int(self, chat_svc):
        """A float still coerces to a positive int, so it bounds rather than falls back."""
        chat_svc.agent_config.api_config = {"default_session_page_size": 3.5}
        ids = [f"session-{i}" for i in range(50)]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            result = chat_svc.list_sessions()

        assert [s.session_id for s in result.data.sessions] == ids[:3]

    @pytest.mark.parametrize("bad_limit", [0, -1, -3])
    def test_non_positive_limit_falls_back_to_the_default_page(self, chat_svc, bad_limit):
        """A negative limit would slice all_ids[offset:-n] and enrich nearly every
        session — the exact sqlite cost this pagination exists to bound."""
        ids = [f"session-{i}" for i in range(300)]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            result = chat_svc.list_sessions(limit=bad_limit)

        assert len(result.data.sessions) == _DEFAULT_SESSION_PAGE_SIZE
        assert fake.get_session_info.call_count == _DEFAULT_SESSION_PAGE_SIZE

    def test_infinite_page_size_config_does_not_break_the_endpoint(self, chat_svc):
        """YAML ``.inf`` parses to float infinity, which int() refuses to convert;
        an uncaught OverflowError would fail every session-list request."""
        chat_svc.agent_config.api_config = {
            "default_session_page_size": float("inf"),
            "max_session_page_size": float("inf"),
        }
        ids = [f"session-{i}" for i in range(300)]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            result = chat_svc.list_sessions()

        assert result.success is True
        assert len(result.data.sessions) == _DEFAULT_SESSION_PAGE_SIZE

    def test_negative_offset_is_clamped_to_the_first_page(self, chat_svc):
        """The route pins ge=0; a direct caller must not slice from the tail."""
        ids = [f"session-{i}" for i in range(10)]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            result = chat_svc.list_sessions(offset=-5, limit=3)

        assert [s.session_id for s in result.data.sessions] == ids[:3]

    def test_subagent_filter_applied_before_pagination(self, chat_svc):
        ids = ["chat_session_a", "sample_agent_session_a", "chat_session_b", "sample_agent_session_b", "chat_session_c"]
        fake = self._fake_session_manager(ids)
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake):
            result = chat_svc.list_sessions(subagent_id="chat", offset=1, limit=1)

        assert [s.session_id for s in result.data.sessions] == ["chat_session_b"]
        assert result.data.total_count == 3


class TestChatServiceDeleteSession:
    """Tests for delete_session."""

    def test_delete_nonexistent_session_succeeds(self, chat_svc):
        """delete_session for unknown session succeeds (no-op)."""
        result = chat_svc.delete_session("nonexistent-session")
        assert result.success is True

    def test_delete_existing_session(self, chat_svc):
        """delete_session removes existing session."""
        sm = SessionManager(session_dir=chat_svc._session_dir)
        sm.create_session("to-delete")

        result = chat_svc.delete_session("to-delete")
        assert result.success is True
        assert chat_svc.session_exists("to-delete") is False


class TestChatServiceGetHistory:
    """Tests for get_history."""

    def test_get_history_nonexistent_session_returns_empty(self, chat_svc):
        """get_history for unknown session returns empty messages."""
        result = chat_svc.get_history("nonexistent-session")
        assert result.success is True
        assert result.data.messages == []
        assert result.data.display_name is None

    def test_get_history_empty_session_returns_success(self, chat_svc):
        """get_history for empty session returns success with empty messages."""
        sm = SessionManager(session_dir=chat_svc._session_dir)
        sm.create_session("empty-hist")

        result = chat_svc.get_history("empty-hist")
        assert result.success is True
        assert result.data.messages == []
        assert result.data.display_name is None

    def test_get_history_keeps_custom_name_after_messages_are_cleared(self, chat_svc):
        sid = "chat_session_cleared"
        manager = SessionManager(session_dir=chat_svc._session_dir, scope="alice")
        session = manager.get_session(sid)
        asyncio.run(session.add_items([{"role": "user", "content": "Weekly figures"}]))
        assert manager.rename_session(sid, "Sales")

        before = chat_svc.get_history(sid, user_id="alice").data
        assert before.display_name == "Sales"
        assert before.messages[0].content[0].payload["content"] == "Weekly figures"

        manager.clear_session(sid)
        after = chat_svc.get_history(sid, user_id="alice").data
        listed = chat_svc.list_sessions(user_id="alice").data.sessions
        assert after.messages == []
        assert after.display_name == next(row.display_name for row in listed if row.session_id == sid) == "Sales"
        assert chat_svc.get_history(sid, user_id="bob").data.display_name is None

    def _assistant_response(self, action_id: str, text: str) -> ActionHistory:
        return ActionHistory(
            action_id=action_id,
            role=ActionRole.ASSISTANT,
            action_type="response",
            status=ActionStatus.SUCCESS,
            output={"is_thinking": False, "response": text},
        )

    def _patch_messages(self, raw_messages: list[dict]) -> AbstractContextManager[MagicMock]:
        fake_sm = MagicMock()
        fake_sm.get_session_messages.return_value = raw_messages
        fake_sm.load_session_meta.return_value = None
        return patch("datus.api.services.chat_service.SessionManager", return_value=fake_sm)

    @pytest.mark.parametrize("dialect", ["databricks", "sqlite"])
    def test_get_history_renders_assistant_actions(self, chat_svc, monkeypatch, dialect):
        """Assistant actions convert to SSE payloads instead of erroring out."""
        raw = [{"role": "assistant", "actions": [self._assistant_response("a1", "hello")]}]
        source = chat_svc.agent_config.current_datasource
        monkeypatch.setattr(chat_svc.agent_config.datasource_configs[source], "type", dialect)
        coordinates = {"datasource": source, "catalog": "samples"}
        with self._patch_messages(raw) as session_manager:
            session_manager.return_value.load_session_meta.side_effect = lambda sid, key, *, read_conn: (
                json.dumps(coordinates) if key == "execution_context" else None
            )
            result = chat_svc.get_history("sid")

        expected = {**coordinates, "schema": ""} if dialect == "databricks" else coordinates
        assert result.data.execution_context == expected

        assert result.success is True
        assert len(result.data.messages) == 1
        assert result.data.messages[0].content[0].payload["content"] == "hello"

    def test_get_history_dedupes_repeated_assistant_text(self, chat_svc):
        """The fingerprint store is a dict of text -> owning message_id, not a set.

        Passing a set made ``_should_skip_duplicate_assistant_message`` raise
        ``'set' object has no attribute 'get'`` and failed the whole endpoint.
        """
        # Distinct action_ids so only the repeated text can drive the dedup.
        raw = [
            {
                "role": "assistant",
                "actions": [self._assistant_response("a1", "same"), self._assistant_response("a2", "same")],
            }
        ]
        with self._patch_messages(raw):
            result = chat_svc.get_history("sid")

        assert result.success is True
        assert len(result.data.messages) == 1

    def _ask_user_pair(self, call_id: str, questions: list[dict], output: dict) -> list[ActionHistory]:
        arguments = json.dumps({"questions": questions}, ensure_ascii=False)
        tool_input = {"function_name": "ask_user", "arguments": arguments}
        return [
            ActionHistory(
                action_id=call_id,
                role=ActionRole.TOOL,
                action_type="ask_user",
                status=ActionStatus.PROCESSING,
                input=tool_input,
            ),
            ActionHistory(
                action_id="complete_" + call_id,
                role=ActionRole.TOOL,
                action_type="ask_user",
                status=ActionStatus.SUCCESS,
                input=tool_input,
                output=output,
            ),
        ]

    def test_get_history_replays_answered_ask_user_as_submitted_card(self, chat_svc):
        """The live INTERACTION card is never persisted; the tool pair rebuilds it."""
        questions = [
            {"title": "Table", "question": "Which table?", "options": ["raw_orders", "raw_users"]},
            {"title": "Cols", "question": "Which columns?", "options": ["id", "name"], "multi_select": True},
        ]
        answers = [
            {"question": "Which table?", "answer": "raw_orders"},
            {"question": "Which columns?", "answer": ["id", "name"]},
        ]
        output = {"success": 1, "error": None, "result": json.dumps(answers)}
        raw = [
            {
                "role": "assistant",
                "actions": [*self._ask_user_pair("call_1", questions, output), self._assistant_response("a1", "ok")],
            }
        ]
        with self._patch_messages(raw):
            result = chat_svc.get_history("sid")

        assert result.success is True
        # The card replaces both the hidden call-tool and its call-tool-result.
        assert [m.content[0].type for m in result.data.messages] == ["user-interaction", "markdown"]
        payload = result.data.messages[0].content[0].payload
        assert payload["interactionKey"] == "call_1"
        assert payload["submitted"] is True
        assert payload["answers"] == [["raw_orders"], ["id", "name"]]
        assert payload["requests"][0]["options"] == [
            {"key": "1", "title": "raw_orders"},
            {"key": "2", "title": "raw_users"},
        ]
        assert payload["requests"][1]["multiSelect"] is True

    def test_get_history_folded_ask_user_result_still_counts_as_tool_result(self, chat_svc):
        """Post-tool thinking text is the visible answer, so the wrapper stays hidden."""
        questions = [{"title": "Table", "question": "Which table?", "options": ["a", "b"]}]
        output = {"success": 1, "error": None, "result": json.dumps([{"question": "Which table?", "answer": "a"}])}
        thinking = ActionHistory(
            action_id="t1",
            role=ActionRole.ASSISTANT,
            action_type="response",
            status=ActionStatus.SUCCESS,
            output={"is_thinking": True, "response": "here is table a"},
        )
        wrapper = ActionHistory(
            action_id="w1",
            role=ActionRole.ASSISTANT,
            action_type="chat_response",
            status=ActionStatus.SUCCESS,
            output={"response": "wrapper text"},
        )
        raw = [
            {
                "role": "assistant",
                "actions": [*self._ask_user_pair("call_1", questions, output), thinking, wrapper],
            }
        ]
        with self._patch_messages(raw):
            result = chat_svc.get_history("sid")

        contents = [m.content[0] for m in result.data.messages]
        assert [c.type for c in contents] == ["user-interaction", "thinking"]
        assert contents[1].payload["content"] == "here is table a"

    @pytest.mark.parametrize("bad_options", [5, "Red,Blue"])
    def test_get_history_skips_card_for_non_list_options(self, chat_svc, bad_options):
        """A malformed stored call must not take the whole history down."""
        questions = [{"title": "Color", "question": "Which color?", "options": bad_options}]
        output = {"success": 1, "error": None, "result": json.dumps([{"question": "Which color?", "answer": "Red"}])}
        raw = [{"role": "assistant", "actions": self._ask_user_pair("call_1", questions, output)}]
        with self._patch_messages(raw):
            result = chat_svc.get_history("sid")

        assert result.success is True
        assert [m.content[0].type for m in result.data.messages] == ["call-tool", "call-tool-result"]

    def test_get_history_keeps_cancelled_ask_user_as_plain_tool_events(self, chat_svc):
        """No answer means no submitted card — the tool pair renders as before."""
        questions = [{"title": "Table", "question": "Which table?", "options": ["a", "b"]}]
        output = {"success": 0, "error": "User cancelled the question", "result": None}
        raw = [{"role": "assistant", "actions": self._ask_user_pair("call_1", questions, output)}]
        with self._patch_messages(raw):
            result = chat_svc.get_history("sid")

        assert [m.content[0].type for m in result.data.messages] == ["call-tool", "call-tool-result"]


class TestChatServiceGetHistorySubagent:
    """Subagent steps live in a nested session; history replays them flat, as live does."""

    MAIN = "chat_session_main0001"
    SUB = "semantic_modeling_session_ab12"
    USER = "alice"

    @staticmethod
    def _tool_pair(call_id: str, name: str, arguments: dict, output: dict) -> list[dict]:
        return [
            {"type": "function_call", "call_id": call_id, "name": name, "arguments": json.dumps(arguments)},
            {"type": "function_call_output", "call_id": call_id, "output": str(output)},
        ]

    @staticmethod
    def _assistant(text: str) -> dict:
        return {"role": "assistant", "type": "message", "content": [{"type": "output_text", "text": text}]}

    def _task_items(self, call_id: str, prompt: str, response: str) -> list[dict]:
        output = {"success": 1, "error": None, "result": {"response": response, "session_id": self.SUB}}
        return self._tool_pair(call_id, "task", {"type": "semantic_modeling", "prompt": prompt}, output)

    def _sub_run(self, prompt: str, call_id: str, answer: str) -> list[dict]:
        read = {"success": 1, "error": None, "result": "orders: ..."}
        return [
            {"role": "user", "content": prompt},
            *self._tool_pair(call_id, "read_file", {"path": "orders.yml"}, read),
            self._assistant(answer),
        ]

    @staticmethod
    def _write(manager: SessionManager, session_id: str, items: list[dict]) -> None:
        asyncio.run(manager.get_session(session_id).add_items(items))

    def _main_manager(self, chat_svc) -> SessionManager:
        return SessionManager(session_dir=chat_svc._session_dir, scope=self.USER)

    def _sub_manager(self, chat_svc) -> SessionManager:
        """Where ``SubAgentTaskTool`` puts a subagent session: under the main one, in the user's scope."""
        return self._nested_sub_manager(chat_svc, scope=self.USER)

    @staticmethod
    def _legacy_sub_manager(chat_svc) -> SessionManager:
        """Pre-fix layout: flat and unscoped (the nesting never took effect)."""
        return SessionManager(session_dir=chat_svc._session_dir)

    def _nested_sub_manager(self, chat_svc, scope=None) -> SessionManager:
        """A nested layout, built by the node's own path rule."""
        from datus.agent.node.agentic_node import AgenticNode

        node = SimpleNamespace(
            agent_config=SimpleNamespace(session_dir=chat_svc._session_dir),
            scope=scope,
            session_subdir=self.MAIN,
            _session_manager=None,
        )
        return AgenticNode.session_manager.fget(node)

    @staticmethod
    def _rows(result) -> list[tuple]:
        rows = []
        for m in result.data.messages:
            c = m.content[0]
            label = c.payload.get("toolName") or c.payload.get("content")
            rows.append((c.type, label, m.depth, m.parent_action_id))
        return rows

    def test_subagent_steps_replay_flat_before_task_result(self, chat_svc):
        self._write(
            self._main_manager(chat_svc),
            self.MAIN,
            [
                {"role": "user", "content": "model the orders table"},
                *self._task_items("call_task1", "build a model", "done"),
                self._assistant("The subagent finished."),
            ],
        )
        self._write(
            self._sub_manager(chat_svc), self.SUB, self._sub_run("build a model", "call_read1", "Model written.")
        )

        result = chat_svc.get_history(self.MAIN, user_id=self.USER)

        assert result.success is True
        assert self._rows(result) == [
            ("markdown", "model the orders table", 0, None),
            ("call-tool", "task", 0, None),
            ("call-tool", "read_file", 1, "call_task1"),
            ("call-tool-result", "read_file", 1, "call_task1"),
            ("thinking", "Model written.", 1, "call_task1"),
            ("call-tool-result", "task", 0, None),
            ("thinking", "The subagent finished.", 0, None),
        ]

    def test_failed_subagent_replays_a_contextual_error_after_its_steps(self, chat_svc):
        description = "Build the market asset model"
        error = f"{description} failed. Could not prepare semantic model 'market_asset'."
        self._write(
            self._main_manager(chat_svc),
            self.MAIN,
            [
                {"role": "user", "content": "Build the asset model"},
                {
                    "type": "function_call",
                    "call_id": "call_task1",
                    "name": "task",
                    "arguments": json.dumps(
                        {"type": "semantic_modeling", "prompt": "Build it", "description": description}
                    ),
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_task1",
                    "output": json.dumps(
                        {
                            "success": 0,
                            "error": error,
                            "result": {"session_id": self.SUB, "task_description": description},
                        }
                    ),
                },
                self._assistant("The model could not be generated."),
            ],
        )
        self._write(self._sub_manager(chat_svc), self.SUB, self._sub_run("Build it", "call_read1", "Validated."))

        result = chat_svc.get_history(self.MAIN, user_id=self.USER)

        assert result.success is True
        parts = [part for message in result.data.messages for part in message.content]
        notices = [part for part in parts if part.type == "error"]
        assert [part.payload["content"] for part in notices] == [error]
        preceding = parts[parts.index(notices[0]) - 1]
        assert preceding.type == "call-tool-result"
        assert preceding.payload["callToolId"] == "call_task1"
        assert preceding.payload["error"] == error

    def test_nested_history_uses_saved_result_contents_from_the_parent_scope(self, chat_svc):
        main = self._main_manager(chat_svc)
        self._write(
            main,
            self.MAIN,
            [
                {"role": "user", "content": "build a model"},
                *self._task_items("call_task1", "build a model", "done"),
            ],
        )
        self._write(self._sub_manager(chat_svc), self.SUB, self._sub_run("build a model", "call_read1", "Done."))
        contents = {}
        for call_id, tool_name, duration, parent in [
            ("call_read1", "read_file", 0.329, "call_task1"),
            ("call_task1", "task", 2.5, None),
        ]:
            contents[call_id] = {
                "tool_call_id": call_id,
                "parent_action_id": parent,
                "parts": [
                    {
                        "type": "call-tool-result",
                        "payload": {
                            "callToolId": call_id,
                            "toolName": tool_name,
                            "duration": duration,
                            "shortDesc": "Done",
                            "result": {"success": 1, "result": "saved result"},
                        },
                    }
                ],
            }
        main.save_message_contents(self.MAIN, contents)
        result = chat_svc.get_history(self.MAIN, user_id=self.USER)
        results = {
            part.payload["callToolId"]: part.payload
            for msg in result.data.messages
            for part in msg.content
            if part.type == "call-tool-result"
        }
        assert results == {call_id: record["parts"][0]["payload"] for call_id, record in contents.items()}

    def test_resumed_subagent_session_replays_each_run_under_its_own_task(self, chat_svc):
        self._write(
            self._main_manager(chat_svc),
            self.MAIN,
            [
                {"role": "user", "content": "model it"},
                *self._task_items("call_task1", "first pass", "v1"),
                *self._task_items("call_task2", "second pass", "v2"),
                self._assistant("Both passes done."),
            ],
        )
        self._write(
            self._sub_manager(chat_svc),
            self.SUB,
            [
                *self._sub_run("first pass", "call_read1", "Pass one."),
                *self._sub_run("second pass", "call_read2", "Pass two."),
            ],
        )

        result = chat_svc.get_history(self.MAIN, user_id=self.USER)

        sub_rows = [(r[1], r[3]) for r in self._rows(result) if r[2] == 1 and r[0] == "thinking"]
        assert sub_rows == [("Pass one.", "call_task1"), ("Pass two.", "call_task2")]

    def test_missing_subagent_session_keeps_history_and_creates_nothing(self, chat_svc):
        self._write(
            self._main_manager(chat_svc),
            self.MAIN,
            [{"role": "user", "content": "model it"}, *self._task_items("call_task1", "p", "done")],
        )

        result = chat_svc.get_history(self.MAIN, user_id=self.USER)

        assert [r[:2] for r in self._rows(result)] == [
            ("markdown", "model it"),
            ("call-tool", "task"),
            ("call-tool-result", "task"),
        ]
        assert not os.path.exists(os.path.join(chat_svc._session_dir, self.MAIN))
        assert not os.path.exists(os.path.join(chat_svc._session_dir, self.USER, self.MAIN))

    def test_flat_unscoped_subagent_session_is_not_read(self, chat_svc):
        """The pre-fix flat layout is shared by every user of the project, so history skips it."""
        self._write(
            self._main_manager(chat_svc),
            self.MAIN,
            [{"role": "user", "content": "model it"}, *self._task_items("call_task1", "p", "done")],
        )
        self._write(self._legacy_sub_manager(chat_svc), self.SUB, self._sub_run("p", "call_read1", "Legacy run."))

        result = chat_svc.get_history(self.MAIN, user_id=self.USER)

        assert [r for r in self._rows(result) if r[2] == 1] == []

    def test_resumed_subagent_session_is_read_once_per_request(self, chat_svc):
        self._write(
            self._main_manager(chat_svc),
            self.MAIN,
            [
                {"role": "user", "content": "model it"},
                *self._task_items("call_task1", "first pass", "v1"),
                *self._task_items("call_task2", "second pass", "v2"),
            ],
        )
        self._write(
            self._sub_manager(chat_svc),
            self.SUB,
            [
                *self._sub_run("first pass", "call_read1", "Pass one."),
                *self._sub_run("second pass", "call_read2", "Pass two."),
            ],
        )
        original = SessionManager.get_session_messages
        with patch.object(SessionManager, "get_session_messages", autospec=True, side_effect=original) as spy:
            chat_svc.get_history(self.MAIN, user_id=self.USER)

        assert [c.args[1] for c in spy.call_args_list].count(self.SUB) == 1

    @pytest.mark.parametrize("session_id", ["..", "a..b", "bad/id"])
    def test_unsafe_session_ids_are_rejected(self, session_id):
        from datus.api.services.chat_service import _is_safe_session_id

        assert _is_safe_session_id(session_id) is False


class TestChatServiceScopePropagation:
    """user_id is propagated as SessionManager.scope for isolation."""

    def _patched_sm(self):
        fake = MagicMock()
        fake.session_exists.return_value = False
        fake.list_session_page.return_value = ([], 0)
        fake.get_session_messages.return_value = []
        return fake

    def test_session_exists_passes_scope(self, chat_svc):
        fake = self._patched_sm()
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake) as cls:
            chat_svc.session_exists("sid", user_id="alice")
            cls.assert_called_once_with(session_dir=chat_svc._session_dir, scope="alice")

    def test_list_sessions_passes_scope(self, chat_svc):
        fake = self._patched_sm()
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake) as cls:
            chat_svc.list_sessions(user_id="bob")
            cls.assert_called_once_with(session_dir=chat_svc._session_dir, scope="bob")

    def test_delete_session_passes_scope(self, chat_svc):
        fake = self._patched_sm()
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake) as cls:
            chat_svc.delete_session("sid", user_id="carol")
            cls.assert_called_once_with(session_dir=chat_svc._session_dir, scope="carol")

    def test_get_history_passes_scope(self, chat_svc):
        fake = self._patched_sm()
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake) as cls:
            chat_svc.get_history("sid", user_id="dave")
            cls.assert_called_once_with(session_dir=chat_svc._session_dir, scope="dave")

    def test_none_user_id_falls_back_to_default_scope(self, chat_svc):
        fake = self._patched_sm()
        with patch("datus.api.services.chat_service.SessionManager", return_value=fake) as cls:
            chat_svc.list_sessions()
            cls.assert_called_once_with(session_dir=chat_svc._session_dir, scope=None)


@pytest.mark.asyncio
class TestChatServiceCompactSession:
    """Tests for compact_session."""

    async def test_compact_nonexistent_session(self, real_agent_config, mock_llm_create):
        """Reject missing and empty sessions without creating any new history."""
        from datus.api.models.cli_models import CompactSessionInput

        svc = ChatService(
            agent_config=real_agent_config,
            task_manager=ChatTaskManager(),
            project_id="test-proj",
        )
        request = CompactSessionInput(session_id="nonexistent")
        result = await svc.compact_session(request)

        assert not result.success and result.errorCode == "SESSION_EMPTY"
        assert not svc.session_exists(request.session_id)
        manager = SessionManager(session_dir=svc._session_dir)
        manager.create_session(request.session_id)
        result = await svc.compact_session(request)
        assert not result.success and result.errorCode == "SESSION_EMPTY"

    async def test_compact_reserves_the_session_until_cleanup(self, real_agent_config, mock_llm_create):
        from datus.api.models.cli_models import CompactSessionInput, StreamChatInput

        registry = ChatTaskManager()
        service = ChatService(real_agent_config, task_manager=registry)
        manager = SessionManager(session_dir=service._session_dir)
        mock_llm_create._session_manager = manager
        sid = "chat_session_concurrent"
        await manager.create_session(sid).add_items([{"role": "user", "content": "Summarize sales"}])
        registry._completed_tasks[sid] = ChatTask(session_id=sid, asyncio_task=None, user_id=None)
        request = CompactSessionInput(session_id=sid)
        started = asyncio.Event()
        release = asyncio.Event()

        async def summarize(*args, **kwargs):
            started.set()
            await release.wait()
            return "Sales", 2

        with patch("datus.agent.node.chat_agentic_node.ChatAgenticNode._summarize_items", summarize):
            task = asyncio.create_task(service.compact_session(request))
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                assert registry.is_session_busy(sid, None)
                assert registry.has_active_tasks()
                assert (await service.compact_session(request)).errorCode == "SESSION_BUSY"
                with pytest.raises(ValueError, match="already running"):
                    await registry.start_chat(real_agent_config, StreamChatInput(message="hello", session_id=sid))
            finally:
                release.set()
                result = await task
            assert result.data.success is True
        assert not registry.is_session_busy(sid, None)
        assert registry.get_task(sid) is None
        await registry.start_chat(real_agent_config, StreamChatInput(message="hi", session_id=sid))
        assert (await service.compact_session(request)).errorCode == "SESSION_BUSY"
        await registry.shutdown()

    async def test_compact_persists_summary_into_session(self, real_agent_config, mock_llm_create):
        """Compaction must keep the database, recent user text and assistant recap.

        This is the regression coverage for the original bug where compact
        deleted the .db and stored the summary only in the discarded node's
        memory, so UI history reads got an empty session and the next
        chat turn had no summary context.
        """
        from datus.api.models.cli_models import CompactSessionInput

        svc = ChatService(
            agent_config=real_agent_config,
            task_manager=ChatTaskManager(),
            project_id="test-proj",
        )

        # Route the mock LLM's session manager to the real on-disk session_dir
        # so that ChatAgenticNode._get_or_create_session loads the same .db
        # we pre-populate below.
        real_sm = SessionManager(session_dir=svc._session_dir)
        mock_llm_create._session_manager = real_sm

        # Pre-create a real chat session with two Q/A pairs.
        session_id = "chat_session_compact_test"
        seeded = real_sm.create_session(session_id)
        await seeded.add_items(
            [
                {"role": "user", "content": "What tables are there?"},
                {"role": "assistant", "content": [{"type": "output_text", "text": "Tables: schools, frpm"}]},
                {"role": "user", "content": "Describe schools."},
                {"role": "assistant", "content": [{"type": "output_text", "text": "schools has cols a, b, c"}]},
            ]
        )

        # Patch the mock LLM's generate_with_tools to return a deterministic
        # summary for the summarization prompt issued inside _manual_compact.
        from unittest.mock import AsyncMock as _AsyncMock

        mock_llm_create.generate_with_tools = _AsyncMock(
            return_value={"content": "Summary of conversation", "usage": {"output_tokens": 42}}
        )

        request = CompactSessionInput(session_id=session_id)
        result = await svc.compact_session(request)

        assert result.success is True
        assert result.data.success is True

        assert result.data.new_token_count is None
        assert result.data.tokens_saved is None
        assert result.data.compression_ratio is None

        # The .db file must still exist — compact no longer deletes it.
        import os

        db_path = os.path.join(svc._session_dir, f"{session_id}.db")
        assert os.path.exists(db_path), "Session .db must be preserved after compact"

        # Re-open the session via a fresh SessionManager to bypass any
        # in-memory caches and verify on-disk state.
        verify_sm = SessionManager(session_dir=svc._session_dir)
        verify_session = verify_sm.get_session(session_id)
        items = await verify_session.get_items()

        assert [item["role"] for item in items] == ["user", "user", "assistant"]
        assert [item["content"][0]["text"] for item in items[:-1]] == ["What tables are there?", "Describe schools."]
        content_blocks = items[-1]["content"]
        assert isinstance(content_blocks, list) and len(content_blocks) == 1
        assert content_blocks[0]["type"] == "output_text"
        body = content_blocks[0]["text"]
        assert "Summary of conversation" in body


@pytest.mark.asyncio
class TestChatServiceStreamChat:
    """Tests for stream_chat."""

    async def test_stream_chat_produces_events(self, real_agent_config, mock_llm_create):
        """stream_chat yields SSE events from the task manager."""
        from datus.api.models.cli_models import StreamChatInput

        svc = ChatService(
            agent_config=real_agent_config,
            task_manager=ChatTaskManager(),
            project_id="test-proj",
        )
        request = StreamChatInput(message="hello", session_id="stream-test")
        events = []
        async for event in svc.stream_chat(request):
            events.append(event)
            if len(events) > 5:
                break
        assert len(events) >= 1
        assert events[0].event == "session"

    async def test_stream_chat_unknown_model_yields_model_not_configured(self, real_agent_config, mock_llm_create):
        """A model param naming a connection this project no longer has is
        reported under its own error_type, which is what remote front-ends
        match on to refresh their model list instead of parsing the message."""
        from datus.api.models.cli_models import StreamChatInput

        svc = ChatService(
            agent_config=real_agent_config,
            task_manager=ChatTaskManager(),
            project_id="test-proj",
        )
        request = StreamChatInput(
            message="hello",
            session_id="unknown-model",
            model="custom/detached-connection",
        )

        events = [event async for event in svc.stream_chat(request)]

        assert len(events) == 1
        assert events[0].event == "error"
        assert events[0].data.error_type == ErrorCode.MODEL_NOT_CONFIGURED.name
        assert "detached-connection" in events[0].data.error

    async def test_stream_chat_duplicate_session_yields_error(self, real_agent_config, mock_llm_create):
        """stream_chat for duplicate session_id yields error event."""
        from datus.api.models.cli_models import StreamChatInput

        tm = ChatTaskManager()
        svc = ChatService(agent_config=real_agent_config, task_manager=tm, project_id="test-proj")

        release_first_task = asyncio.Event()

        class BlockingNode:
            """Keep the first task running so duplicate-session handling is deterministic."""

            def __init__(self, session_id: str):
                self.session_id = session_id

            async def execute_stream_with_interactions(self, action_history):
                if False:
                    yield None
                await release_first_task.wait()

            async def get_last_turn_usage(self):
                return None

        # Mock _create_node to avoid real storage initialization and keep the task active.
        with patch.object(tm, "_create_node", return_value=BlockingNode("dup-stream")):
            request1 = StreamChatInput(message="first", session_id="dup-stream")
            stream1 = svc.stream_chat(request1)
            stream2 = None
            try:
                first_event = await asyncio.wait_for(anext(stream1), timeout=2)
                assert first_event.event == "session"
                assert "dup-stream" in tm._tasks

                request2 = StreamChatInput(message="second", session_id="dup-stream")
                stream2 = svc.stream_chat(request2)
                duplicate_event = await asyncio.wait_for(anext(stream2), timeout=2)
                assert duplicate_event.event == "error"
            finally:
                release_first_task.set()
                await stream1.aclose()
                if stream2 is not None:
                    await stream2.aclose()
                await tm.shutdown()


@pytest.mark.parametrize("saved_action", [False, True])
@pytest.mark.parametrize("following_turn", [False, True])
def test_interrupted_review_history_preserves_user_text_and_frozen_tool_card(chat_svc, saved_action, following_turn):
    manager = SessionManager(session_dir=chat_svc._session_dir, scope="review_owner")
    sid = "chat_review_interrupted"
    asyncio.run(manager.get_session(sid).add_items([{"role": "user", "content": "Plan the order metrics"}]))
    if saved_action:
        asyncio.run(
            manager.get_session(sid).add_items(
                [
                    {
                        "role": "assistant",
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Previous proposal reviewed"}],
                    }
                ]
            )
        )
    preview = {
        "filePath": ".datus/semantic-model-plans/sales/semantic-model-plan.json",
        "oldText": "",
        "newText": "frozen cancelled proposal",
    }
    parts = [
        {
            "type": "call-tool",
            "payload": {
                "callToolId": "review",
                "toolName": "write_semantic_model_plan_file",
                "toolParams": {"model_name": "sales"},
                "preview": preview,
                "proxied": True,
            },
        },
        {
            "type": "call-tool-result",
            "payload": {
                "callToolId": "review",
                "toolName": "write_semantic_model_plan_file",
                "duration": 1,
                "shortDesc": "",
                "result": {"success": 1, "result": {"review_status": "cancelled"}},
            },
        },
    ]
    manager.save_message_contents(sid, {"review": {"tool_call_id": "review", "parts": parts}})
    if following_turn:
        asyncio.run(manager.get_session(sid).add_items([{"role": "user", "content": "Next request"}]))
    history = chat_svc.get_history(sid, user_id="review_owner")
    assert history.success is True
    rendered = [
        (message.role, part.type, part.payload) for message in history.data.messages for part in message.content
    ]
    assert rendered == (
        [("user", "markdown", {"content": "Plan the order metrics"})]
        + ([("assistant", "thinking", {"content": "Previous proposal reviewed"})] if saved_action else [])
        + [("assistant", part["type"], part["payload"]) for part in parts]
        + ([("user", "markdown", {"content": "Next request"})] if following_turn else [])
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome", ["success", "summary_error", "setup_error", "cancel_summary", "cancel_rewrite", "cancel_cleanup"]
)
async def test_compact_returns_owned_database_lease(real_agent_config, mock_llm_create, monkeypatch, outcome):
    import gc

    from datus.agent.node.chat_agentic_node import ChatAgenticNode
    from datus.api.models.cli_models import CompactSessionInput
    from datus.tools.db_tools import db_manager

    config = real_agent_config
    pool = db_manager.DBManager(config.datasource_configs)
    monkeypatch.setattr(db_manager, "_factory", lambda _: pool)
    nodes = []
    summary_started = asyncio.Event()
    release_summary = asyncio.Event()
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    close = ChatAgenticNode.aclose

    def create_node(**kwargs):
        node = ChatAgenticNode(**kwargs)
        nodes.append(node)
        assert sum(pool._leases.values()) > 0
        return node

    async def summarize(*args, **kwargs):
        summary_started.set()
        if outcome == "summary_error":
            raise RuntimeError("Summary failed")
        if outcome == "cancel_summary":
            await release_summary.wait()
        return "Summary of prior context", 5

    async def close_node(node):
        if outcome == "cancel_cleanup":
            cleanup_started.set()
            await release_cleanup.wait()
        await close(node)

    def fail_session_setup(node):
        raise RuntimeError("Session setup failed")

    monkeypatch.setattr("datus.api.services.chat_service.ChatAgenticNode", create_node)
    monkeypatch.setattr(ChatAgenticNode, "_summarize_items", summarize)
    monkeypatch.setattr(ChatAgenticNode, "aclose", close_node)
    if outcome == "setup_error":
        monkeypatch.setattr(ChatAgenticNode, "_get_or_create_session", fail_session_setup)

    gc_was_enabled = gc.isenabled()
    gc.disable()
    service = ChatService(config, task_manager=ChatTaskManager())
    manager = SessionManager(session_dir=service._session_dir)
    mock_llm_create._session_manager = manager
    sid = "compact-leases"
    session = manager.create_session(sid)
    await session.add_items([{"role": "user", "content": "hello"}])
    replay = ChatTask(session_id=sid, asyncio_task=None, user_id=None)
    service._task_manager._completed_tasks[sid] = replay

    if outcome == "cancel_rewrite":
        replace_items = type(session).replace_items

        async def cancel_after_commit(*args, **kwargs):
            await replace_items(*args, **kwargs)
            # Cancel the caller while the shielded rewrite finishes its bookkeeping.
            runner.cancel()

        monkeypatch.setattr(type(session), "replace_items", cancel_after_commit)

    runner = asyncio.create_task(service.compact_session(CompactSessionInput(session_id=sid)))
    try:
        if outcome == "cancel_rewrite":
            with pytest.raises(asyncio.CancelledError):
                await runner
            assert "Summary of prior context" in str(await session.get_items())
        elif outcome.startswith("cancel_"):
            barrier = summary_started if outcome == "cancel_summary" else cleanup_started
            waiter = asyncio.create_task(barrier.wait())
            try:
                await asyncio.wait({runner, waiter}, timeout=3, return_when=asyncio.FIRST_COMPLETED)
                assert barrier.is_set(), "Compaction skipped the requested lifecycle stage"
                assert sum(pool._leases.values()) > 0
                assert runner.cancel()
                await asyncio.sleep(0)
                assert not (cleanup_started.is_set() and runner.done())
                release_cleanup.set()
                with pytest.raises(asyncio.CancelledError):
                    await runner
            finally:
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)
        else:
            result = await runner
            if outcome == "setup_error":
                assert result.success is False
                assert result.errorCode == "SESSION_COMPACT_ERROR"
                assert result.errorMessage == "Session setup failed"
            else:
                assert result.success is True
                assert result.data.success is (outcome == "success")
                assert result.data.error == ("Compact failed" if outcome == "summary_error" else None)
        assert nodes
        rewritten = outcome in {"success", "cancel_rewrite", "cancel_cleanup"}
        assert service._task_manager.get_task(sid) is (None if rewritten else replay)
        assert not service._task_manager.has_active_tasks()
        assert sum(pool._leases.values()) == 0
        with pool.acquire_conn(config.current_datasource) as connector:
            assert connector.execute_query("SELECT 1 AS ready", result_format="list").sql_return == [{"ready": 1}]
        assert sum(pool._leases.values()) == 0
        assert db_manager.db_manager_instance(config.datasource_configs) is pool
    finally:
        release_summary.set()
        release_cleanup.set()
        await asyncio.gather(runner, return_exceptions=True)
        for node in nodes:
            await close(node)
        pool.close()
        if gc_was_enabled:
            gc.enable()


def test_session_page_filters_before_stat_and_retains_stable_ties(tmp_path):
    from contextlib import nullcontext

    sm = SessionManager(session_dir=str(tmp_path))
    visited = []

    def entry(name, modified):
        def stat():
            visited.append(name)
            if modified is None:
                raise FileNotFoundError(name)
            return SimpleNamespace(st_mtime=modified)

        return SimpleNamespace(name=name + ".db", stat=stat)

    entries = [
        entry("legacy", 5),
        entry("other_session_a", 8),
        entry("chat_session_deleted", None),
        entry("chat_session_b", 5),
        entry("chat_session_c", 10),
    ]
    with patch("os.scandir", return_value=nullcontext(iter(entries))):
        page, total = sm.list_session_page(offset=1, limit=1, subagent_id="chat")
    assert (page, total) == (["legacy"], 3)
    assert "other_session_a" not in visited
