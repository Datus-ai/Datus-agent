# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Session management wrapper for LLM models using OpenAI Agents Python session approach."""

import ast
import asyncio
import heapq
import json
import os
import re
import sqlite3
import uuid
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional

from agents.extensions.memory import AdvancedSQLiteSession

from datus.models.history_archive import HistoryArchive, HistoryArchiveReadError
from datus.models.sqlite_session import (
    CONTEXT_USED_RESET_SQL,
    DERIVED_SESSION_META_KEYS,
    MAX_SESSION_TITLE_CHARS,
    SESSION_CONTEXT_USED_KEY,
    SESSION_META_TABLE,
    SESSION_TITLE_KEY,
    DatusSQLiteSession,
)
from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus
from datus.storage.session_state import ContextState
from datus.utils.async_utils import run_async
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.json_utils import llm_result2json
from datus.utils.loggings import get_logger
from datus.utils.message_utils import (
    assistant_text_blocks,
    extract_user_input,
    is_compact_resume_text,
    merge_assistant_response,
)
from datus.utils.session_read_timing import read_stage
from datus.utils.time_utils import to_utc_iso

logger = get_logger(__name__)


@contextmanager
def _open_sqlite(db_path: str | Path, *, timeout: float = 5.0) -> Iterator[sqlite3.Connection]:
    """Finish the transaction before closing a short-lived SQLite connection."""
    with closing(sqlite3.connect(db_path, timeout=timeout)) as conn, conn:  # noqa: TID251
        yield conn


@contextmanager
def session_read_snapshot(
    path: Path | str, read_conn: sqlite3.Connection | None = None
) -> Iterator[sqlite3.Connection]:
    """Borrow the caller's transaction, or own one read-only SQLite snapshot."""
    if read_conn is not None:
        yield read_conn
        return

    read_stage("sqlite_open")
    uri = Path(path).absolute().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=5)) as conn:  # noqa: TID251
        conn.execute("PRAGMA query_only = ON")
        with conn:
            conn.execute("BEGIN")
            read_stage("sqlite_query")
            try:
                yield conn
            finally:
                read_stage("sqlite_close")


async def close_in_worker_thread(close: Callable[[], Any]) -> Any:
    """Run a blocking ``close`` off the event loop and let it finish even if the caller is cancelled.

    SQLite session closes wait for the session's file lock, which a worker
    thread can hold for the duration of a busy write. Callers release their
    sessions before closing them, so a close that never ran could not be
    retried: cancellations, however many, are deferred until the close is done.
    """
    task = asyncio.ensure_future(asyncio.to_thread(close))
    cancelled = False
    while not task.done():
        try:
            # ``wait`` neither cancels ``task`` nor raises its exception.
            await asyncio.wait({task})
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError()
    return task.result()


if TYPE_CHECKING:
    from datus.utils.path_manager import DatusPathManager


DEFAULT_CHAT_AGENT = "chat"
SESSION_DISPLAY_NAME_KEY = "display_name"
SessionUsageRevision = tuple[tuple[int, int, int] | None, tuple[int, int, int] | None]


@dataclass(frozen=True)
class SessionTurnCheckpoint:
    """Durable session boundary captured immediately before a new turn."""

    max_message_id: int = 0
    max_sequence_number: int = 0
    max_user_turn_number: int = 0


def extract_agent_from_session_id(session_id: str) -> str:
    """Return the agent name encoded in *session_id*.

    Session IDs produced by the CLI and API follow the pattern
    ``{agent_name}_session_{uuid}``. Legacy IDs that lack the ``_session_``
    delimiter are treated as belonging to the default chat agent.
    """
    if "_session_" in session_id:
        return session_id.rsplit("_session_", 1)[0]
    return DEFAULT_CHAT_AGENT


def session_matches_agent(session_id: str, agent_name: Optional[str]) -> bool:
    """True when *session_id* belongs to *agent_name*.

    ``None`` / empty / ``"chat"`` all resolve to the default chat agent, so
    legacy (prefix-less) sessions are surfaced under chat.
    """
    target = agent_name or DEFAULT_CHAT_AGENT
    return extract_agent_from_session_id(session_id) == target


class SessionManager:
    """
    Manages sessions for multi-turn conversations across LLM models.

    Internally uses SQLiteSession from OpenAI Agents Python for robust session handling,
    but exposes a simple external interface that hides the complexity.
    """

    def __init__(
        self,
        session_dir: Optional[str] = None,
        scope: Optional[str] = None,
        *,
        path_manager: Optional["DatusPathManager"] = None,
        agent_config: Optional[Any] = None,
    ):
        """
        Initialize the session manager.

        Args:
            session_dir: Optional custom session directory path. When provided,
                sessions are stored in this directory (used by SaaS backend for
                per-project session isolation). When None, falls back to the
                default {agent.home}/sessions path.
            scope: Optional scope name for session directory isolation.
                When provided, sessions are stored under {session_dir}/{scope}/.
                When None or empty, sessions are stored directly in {session_dir}/
                (backward compatible with previous behavior).
                Only alphanumerics, hyphens, and underscores are allowed.
        """
        if session_dir and str(session_dir).strip():
            self.session_dir = str(session_dir)
        else:
            from datus.utils.path_manager import get_path_manager

            self.session_dir = str(get_path_manager(path_manager=path_manager, agent_config=agent_config).sessions_dir)

        # Apply scope subdirectory only when explicitly provided
        if scope and scope.strip():
            resolved_scope = scope.strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]+", resolved_scope):
                raise DatusException(
                    ErrorCode.COMMON_VALIDATION_FAILED,
                    message=f"Invalid scope: {resolved_scope!r}. "
                    "Scope may only contain alphanumerics, hyphens, and underscores.",
                )
            self.session_dir = os.path.join(self.session_dir, resolved_scope)
        os.makedirs(self.session_dir, exist_ok=True)
        self._sessions: Dict[str, AdvancedSQLiteSession] = {}
        # Kept for cleanup: the legacy per-session JSON state file lives under
        # ``{project_data_dir}/state/``, outside ``session_dir``, and
        # ``delete_session`` has to be able to resolve it — otherwise a deleted
        # conversation leaves its plan-mode payload (``plan_file_path``
        # included) behind.
        self._path_manager = path_manager
        self._agent_config = agent_config

    # Shared pattern for validating session IDs.
    # Allows alphanumerics, hyphens, underscores, and dots.
    _SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        """Validate that a session ID is safe for use in file paths.

        Allows only alphanumerics, hyphens, underscores, and dots.
        Raises ValueError if the session ID contains unsafe characters.
        """
        if not SessionManager._SESSION_ID_RE.fullmatch(session_id):
            raise ValueError(
                f"Invalid session ID: {session_id!r}. "
                "Session IDs may only contain alphanumerics, hyphens, underscores, and dots."
            )
        return session_id

    def get_session(self, session_id: str) -> AdvancedSQLiteSession:
        """
        Get or create a session with the given ID.

        Args:
            session_id: Unique identifier for the session

        Returns:
            AdvancedSQLiteSession instance for the given session ID
        """
        self._validate_session_id(session_id)
        if session_id not in self._sessions:
            db_path = os.path.join(self.session_dir, f"{session_id}.db")
            session = DatusSQLiteSession(
                session_id=session_id,
                db_path=db_path,
                create_tables=True,
            )
            self._sessions[session_id] = session
            return session

        return self._sessions[session_id]

    def create_session(self, session_id: str) -> AdvancedSQLiteSession:
        """
        Create a new session or get existing one.

        Args:
            session_id: Unique identifier for the session

        Returns:
            AdvancedSQLiteSession instance
        """
        return self.get_session(session_id)

    def clear_session(self, session_id: str) -> None:
        """
        Clear all conversation history for a session.

        Args:
            session_id: Session ID to clear
        """
        # Load session from disk if not in memory
        session = self.get_session(session_id) if self.session_exists(session_id) else self._sessions.get(session_id)
        if session:
            run_async(session.clear_session())
            db_path = os.path.join(self.session_dir, f"{session_id}.db")
            with _open_sqlite(db_path) as conn:
                conn.execute(self._MESSAGE_CONTENTS_DDL)
                conn.execute("DELETE FROM chat_message_contents WHERE session_id = ?", (session_id,))
            logger.debug(f"Cleared session: {session_id}")
        else:
            logger.warning(f"Attempted to clear non-existent session: {session_id}")
        # Clearing history is a session rebuild: drop the frozen system prompt
        # so the next turn re-bakes it instead of replaying pre-clear context.
        self.delete_system_prompt_snapshot(session_id)
        self.save_context_state(session_id, ContextState())
        self.clear_session_title(session_id)

    def clear_session_title(self, session_id: str) -> None:
        """Forget the recorded title so the next message renames the session.

        ``/clear`` restarts the conversation, and the old opening message stops
        describing what follows. Compaction deliberately does *not* come
        through here: it rewrites history via ``replace_items`` and the same
        chat continues, so it keeps its title.
        """
        self._validate_session_id(session_id)
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        if os.path.exists(db_path):
            try:
                with _open_sqlite(db_path) as conn:
                    if self._table_exists(conn, "session_meta"):
                        conn.execute(
                            "DELETE FROM session_meta WHERE session_id = ? AND key = ?",
                            (session_id, SESSION_TITLE_KEY),
                        )
            except sqlite3.Error as exc:
                logger.warning("Failed to clear the title of session %s: %s", session_id, exc)
        # A cached session stops recording once it has written a title, so the
        # row alone is not enough — the live object has to be told as well.
        forget = getattr(self._sessions.get(session_id), "forget_recorded_title", None)
        if callable(forget):
            forget()

    def save_context_state(self, session_id: str, state: ContextState) -> None:
        """Store the measured occupancy beside the transactional history.

        See :meth:`save_session_meta` for the ghost-session and write-failure
        guarantees this inherits.
        """
        self.save_session_meta(session_id, SESSION_CONTEXT_USED_KEY, json.dumps(asdict(state)))

    def load_context_state(self, session_id: str) -> Optional[ContextState]:
        """Read the durable measurement, or ``None`` when none was recorded.

        ``None`` and a recorded zero are different answers: the first lets the
        caller fall through to the legacy JSON mirror, the second is a session
        whose reading a rewrite has invalidated. A bare number, such as that
        zero, is an input reading without a known output.
        """
        raw = self.load_session_meta(session_id, SESSION_CONTEXT_USED_KEY)
        if raw is None:
            return None
        try:
            value = json.loads(raw)
            return ContextState.from_dict(value if isinstance(value, dict) else {"last_call_input_tokens": value})
        except (TypeError, ValueError):
            logger.warning("Ignoring unreadable occupancy %r for session %s", raw, session_id)
            return ContextState()

    def checkpoint_turn(self, session_id: str) -> Optional[SessionTurnCheckpoint]:
        """Capture the SQLite boundary before dispatching a model turn.

        The database can legitimately not exist yet for a brand-new node; in
        that case the empty checkpoint still identifies everything written by
        the upcoming turn.
        """
        self._validate_session_id(session_id)
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        if not os.path.exists(db_path):
            return SessionTurnCheckpoint()

        try:
            with _open_sqlite(db_path) as conn:
                max_message_id = 0
                max_sequence_number = 0
                max_user_turn_number = 0
                if self._table_exists(conn, "agent_messages"):
                    row = conn.execute(
                        "SELECT COALESCE(MAX(id), 0) FROM agent_messages WHERE session_id = ?",
                        (session_id,),
                    ).fetchone()
                    max_message_id = int(row[0] or 0) if row else 0
                if self._table_exists(conn, "message_structure"):
                    row = conn.execute(
                        "SELECT COALESCE(MAX(sequence_number), 0), "
                        "COALESCE(MAX(user_turn_number), 0) "
                        "FROM message_structure WHERE session_id = ?",
                        (session_id,),
                    ).fetchone()
                    if row:
                        max_sequence_number = int(row[0] or 0)
                        max_user_turn_number = int(row[1] or 0)
                return SessionTurnCheckpoint(
                    max_message_id=max_message_id,
                    max_sequence_number=max_sequence_number,
                    max_user_turn_number=max_user_turn_number,
                )
        except sqlite3.Error as exc:
            logger.warning("Failed to checkpoint session %s before turn: %s", session_id, exc)
            # Never substitute an empty boundary for a failed read: doing so
            # could make a later rollback delete pre-existing history.
            return None

    def rollback_turn(self, session_id: str, checkpoint: Optional[SessionTurnCheckpoint]) -> None:
        """Atomically remove everything persisted after *checkpoint*.

        ``AdvancedSQLiteSession.pop_item`` only removes ``agent_messages`` and
        leaves orphaned ``message_structure`` metadata. This repository-owned
        rollback deletes both sides, along with usage rows for the cancelled
        turn, so the next model call observes the exact pre-turn session.
        """
        self._validate_session_id(session_id)
        if checkpoint is None:
            logger.warning("Skipping unanswered-turn rollback for %s: no safe checkpoint", session_id)
            return
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        if not os.path.exists(db_path):
            return

        try:
            with _open_sqlite(db_path) as conn:
                conn.execute("BEGIN IMMEDIATE")
                HistoryArchive(conn, Path(db_path), session_id).truncate(checkpoint.max_message_id)
                if self._table_exists(conn, "message_structure"):
                    conn.execute(
                        "DELETE FROM message_structure "
                        "WHERE session_id = ? AND "
                        "(sequence_number > ? OR message_id IN ("
                        "SELECT id FROM agent_messages WHERE session_id = ? AND id > ?"
                        "))",
                        (
                            session_id,
                            checkpoint.max_sequence_number,
                            session_id,
                            checkpoint.max_message_id,
                        ),
                    )
                if self._table_exists(conn, "chat_message_contents"):
                    conn.execute(
                        "DELETE FROM chat_message_contents WHERE session_id = ? AND message_id > ?",
                        (session_id, checkpoint.max_message_id),
                    )
                if self._table_exists(conn, "agent_messages"):
                    conn.execute(
                        "DELETE FROM agent_messages WHERE session_id = ? AND id > ?",
                        (session_id, checkpoint.max_message_id),
                    )
                if self._table_exists(conn, "turn_usage"):
                    conn.execute(
                        "DELETE FROM turn_usage WHERE session_id = ? AND user_turn_number > ?",
                        (session_id, checkpoint.max_user_turn_number),
                    )
                if self._table_exists(conn, "user_message_context"):
                    conn.execute(
                        "DELETE FROM user_message_context WHERE session_id = ? AND user_turn_number > ?",
                        (session_id, checkpoint.max_user_turn_number),
                    )
                if self._table_exists(conn, "running_turn_usage"):
                    conn.execute("DELETE FROM running_turn_usage WHERE session_id = ?", (session_id,))
                conn.execute(SESSION_META_TABLE)
                conn.execute(CONTEXT_USED_RESET_SQL, (session_id, SESSION_CONTEXT_USED_KEY))
                conn.commit()
        except sqlite3.Error as exc:
            logger.warning("Failed to roll back unanswered turn for session %s: %s", session_id, exc)

    @staticmethod
    def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        ).fetchone()
        return row is not None

    # ------------------------------------------------------------------
    # System-prompt snapshot persistence
    # ------------------------------------------------------------------
    # The finalized system prompt of a session is frozen on the first LLM
    # call and replayed verbatim on every later turn so the provider-side
    # prefix cache (Anthropic ephemeral / OpenAI prompt_cache_key) stays
    # warm. The snapshot lives next to the session db. Multi-process note:
    # when a CLI and an API server share a session dir the last writer wins
    # on disk; rebuilt prompts for the same meta are semantically equivalent
    # and the live datasource/dialect is injected per turn in the user
    # message, so a stale snapshot can never emit a wrong dialect.

    _SNAPSHOT_SCHEMA_VERSION = 1

    def _snapshot_path(self, session_id: str) -> str:
        self._validate_session_id(session_id)
        return os.path.join(self.session_dir, f"{session_id}.sysprompt.json")

    def save_system_prompt_snapshot(self, session_id: str, prompt: str, meta: Dict[str, Any]) -> None:
        """Persist the finalized system prompt plus its invalidation metadata.

        ``meta`` carries the identity keys (node_name, prompt_version,
        model_name) the consumer compares before replaying; a mismatch on any
        key triggers a rebuild that overwrites this file. Written atomically
        (``.tmp`` then ``os.replace``) so a crash mid-write never leaves a
        truncated snapshot. A disk failure only logs a warning — the caller
        already holds the freshly built prompt for this turn.
        """
        path = self._snapshot_path(session_id)
        payload: Dict[str, Any] = {"schema_version": self._SNAPSHOT_SCHEMA_VERSION, "prompt": prompt, **meta}
        tmp_path = f"{path}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp_path, path)
            logger.debug(f"Saved system-prompt snapshot: {path}")
        except OSError as exc:
            logger.warning("Failed to save system-prompt snapshot %s: %s", path, exc)
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass

    def load_system_prompt_snapshot(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Return the stored snapshot payload, or ``None`` when unusable.

        Missing file, corrupt JSON, a non-dict payload, a schema-version
        mismatch, or a non-string prompt all yield ``None`` so the caller
        transparently rebuilds and overwrites. Meta comparison is the
        caller's job — the full payload is returned for that purpose.
        """
        path = self._snapshot_path(session_id)
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load system-prompt snapshot %s: %s", path, exc)
            return None
        if not isinstance(payload, dict) or payload.get("schema_version") != self._SNAPSHOT_SCHEMA_VERSION:
            return None
        if not isinstance(payload.get("prompt"), str):
            return None
        return payload

    def delete_system_prompt_snapshot(self, session_id: str) -> None:
        """Delete the snapshot file (best-effort, idempotent)."""
        path = self._snapshot_path(session_id)
        try:
            os.remove(path)
            logger.debug(f"Deleted system-prompt snapshot: {path}")
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("Failed to delete system-prompt snapshot %s: %s", path, exc)

    def delete_session(self, session_id: str) -> None:
        """
        Delete a session and its database file.

        Args:
            session_id: Session ID to delete
        """
        self._validate_session_id(session_id)
        # Remove from in-memory cache if present, closing its connections before the files go.
        self._close_sdk_session(self._sessions.pop(session_id, None))

        # Delete the database file and SQLite WAL/SHM files if they exist on disk
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        if os.path.exists(db_path):
            os.remove(db_path)
            for suffix in ("-shm", "-wal"):
                wal_path = db_path + suffix
                if os.path.exists(wal_path):
                    os.remove(wal_path)
            logger.debug(f"Deleted session: {session_id}")
        else:
            logger.warning(f"Attempted to delete non-existent session: {session_id}")

        # Compact archive directory lives alongside the db file as
        # ``{session_dir}/{session_id}/`` (auto-created by
        # ``path_manager.session_data_dir``). Drop it on session delete so
        # JSONL history dumps and archived tool I/O don't outlive the
        # session they belong to. Best-effort: a permission error or stale
        # file lock should not block the db cleanup.
        archive_root = os.path.join(self.session_dir, session_id)
        if os.path.isdir(archive_root):
            try:
                import shutil

                shutil.rmtree(archive_root)
                logger.debug(f"Deleted session archive dir: {archive_root}")
            except OSError as exc:
                logger.warning("Failed to remove session archive dir %s: %s", archive_root, exc)

        # The frozen system prompt belongs to the deleted conversation.
        self.delete_system_prompt_snapshot(session_id)

        # So does the legacy JSON state mirror, which sessions predating
        # ``session_meta`` still carry.
        self._delete_agent_state_file(session_id)

    def _delete_agent_state_file(self, session_id: str) -> None:
        """Remove a session's legacy JSON state mirror (best-effort, idempotent).

        Sessions created before plan mode and the occupancy reading moved into
        ``session_meta`` keep a ``{project_data_dir}/state/{session_id}.json``
        file. It sits outside ``session_dir``, so nothing else in this class
        reaches it.
        """
        try:
            from datus.utils.path_manager import get_path_manager

            path = get_path_manager(path_manager=self._path_manager, agent_config=self._agent_config).agent_state_path(
                session_id
            )
        except Exception as exc:  # noqa: BLE001 — cleanup must never fail a delete
            logger.debug("agent_state_path unavailable for session %s: %s", session_id, exc)
            return
        try:
            os.remove(path)
            logger.debug(f"Deleted legacy session state file: {path}")
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("Failed to remove session state file %s: %s", path, exc)

    def copy_session(self, source_session_id: str, target_node_name: str) -> str:
        """Copy a session to a new one with a different node-name prefix.

        All messages and turn_usage rows are copied.  The new session_id uses
        ``target_node_name`` as prefix so that
        :meth:`ChatCommands._extract_node_type_from_session_id` resolves the
        correct node type.

        Args:
            source_session_id: The session to copy from.
            target_node_name: Node name for the new session_id prefix
                (e.g. ``"gen_sql"``, ``"chat"``).

        Returns:
            The new session ID.
        """
        self._validate_session_id(source_session_id)
        new_session_id = f"{target_node_name}_session_{uuid.uuid4().hex[:8]}"

        source_db_path = os.path.join(self.session_dir, f"{source_session_id}.db")
        if not os.path.exists(source_db_path):
            # No persisted session data to copy; return new id so the node starts fresh
            return new_session_id

        # Read all messages, message_structure, and turn_usage from source.
        # We must preserve agent_messages.id so that message_structure.message_id
        # references remain valid in the new DB; AdvancedSQLiteSession.get_items()
        # relies on a JOIN between agent_messages and message_structure, so copying
        # agent_messages alone would result in an empty conversation history.
        with _open_sqlite(source_db_path) as src_conn:
            src_conn.execute("BEGIN")
            cursor = src_conn.cursor()
            cursor.execute(
                "SELECT id, message_data, created_at FROM agent_messages WHERE session_id = ? ORDER BY id",
                (source_session_id,),
            )
            message_rows = cursor.fetchall()

            structure_rows: list = []
            try:
                cursor.execute(
                    "SELECT message_id, branch_id, message_type, sequence_number, "
                    "user_turn_number, branch_turn_number, tool_name, created_at "
                    "FROM message_structure WHERE session_id = ? ORDER BY sequence_number",
                    (source_session_id,),
                )
                structure_rows = cursor.fetchall()
            except sqlite3.OperationalError:
                pass

            turn_usage_rows: list = []
            try:
                cursor.execute(
                    "SELECT branch_id, user_turn_number, requests, input_tokens, "
                    "output_tokens, total_tokens, input_tokens_details, "
                    "output_tokens_details, created_at "
                    "FROM turn_usage WHERE session_id = ?",
                    (source_session_id,),
                )
                turn_usage_rows = cursor.fetchall()
            except sqlite3.OperationalError:
                pass

            # Carry the title over: a compacted source has no user rows left
            # for the copy's own scan to find, so without this the new session
            # would list as untitled.
            meta_rows = self._read_session_meta(cursor, source_session_id)
            hidden_through = HistoryArchive(src_conn, Path(source_db_path), source_session_id).hidden_through
            content_rows = self._read_message_contents(src_conn, source_session_id)

        # Materialize tables in the new DB first (short-lived session is released
        # before bulk inserts), then use a single raw connection with executemany
        # for all writes. Avoids two concurrent connections on the same file and
        # is substantially faster for long histories.
        new_db_path = os.path.join(self.session_dir, f"{new_session_id}.db")
        self._close_sdk_session(DatusSQLiteSession(session_id=new_session_id, db_path=new_db_path, create_tables=True))

        with _open_sqlite(new_db_path) as new_conn:
            new_conn.execute(
                "INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)",
                (new_session_id,),
            )
            # Preserve id to keep message_structure.message_id references valid.
            new_conn.executemany(
                "INSERT INTO agent_messages (id, session_id, message_data, created_at) VALUES (?, ?, ?, ?)",
                [
                    (msg_id, new_session_id, message_data, created_at)
                    for msg_id, message_data, created_at in message_rows
                ],
            )
            new_conn.executemany(
                "INSERT INTO message_structure "
                "(session_id, message_id, branch_id, message_type, sequence_number, "
                "user_turn_number, branch_turn_number, tool_name, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(new_session_id, *row) for row in structure_rows],
            )
            new_conn.executemany(
                "INSERT OR IGNORE INTO turn_usage "
                "(session_id, branch_id, user_turn_number, requests, input_tokens, "
                "output_tokens, total_tokens, input_tokens_details, "
                "output_tokens_details, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(new_session_id, *row) for row in turn_usage_rows],
            )
            self._write_session_meta(new_conn, new_session_id, meta_rows)
            if hidden_through:
                # The branch starts from copied model context, so its own
                # transcript inherits the visibility boundary, not the files.
                cutoff = min(hidden_through, max((row[0] for row in message_rows), default=0))
                HistoryArchive(new_conn, Path(new_db_path), new_session_id).write_segment([], cutoff)
            new_conn.execute(self._MESSAGE_CONTENTS_DDL)
            new_conn.executemany(
                "INSERT OR REPLACE INTO chat_message_contents VALUES (?, ?, ?)",
                [(new_session_id, message_id, json.dumps(parts)) for message_id, parts in content_rows.items()],
            )
            new_conn.commit()

        # Cache a fresh session pointing at the populated DB (tables already
        # exist). Must be a ``DatusSQLiteSession``: the rest of the process
        # calls ``replace_items`` / ``forget_recorded_title`` on whatever
        # ``get_session`` hands back, and the SDK base class has neither.
        self._sessions[new_session_id] = DatusSQLiteSession(
            session_id=new_session_id, db_path=new_db_path, create_tables=False
        )

        logger.info(
            f"Copied session {source_session_id} -> {new_session_id} "
            f"({len(message_rows)} messages, {len(structure_rows)} structure rows, "
            f"{len(turn_usage_rows)} turn_usage rows)"
        )
        return new_session_id

    def rewind_session(
        self,
        source_session_id: str,
        up_to_user_turn: int,
        include_assistant_response: bool = True,
    ) -> str:
        """
        Create a new session by copying messages up to a given user turn from an existing session.

        Args:
            source_session_id: The session to copy from
            up_to_user_turn: Keep messages up to and including this user turn number (1-based)
            include_assistant_response: If True, also include the assistant response after the last user turn

        Returns:
            The new session ID
        """
        self._validate_session_id(source_session_id)
        if up_to_user_turn < 1:
            raise ValueError("up_to_user_turn must be >= 1")
        # Extract node type and generate new session ID
        if "_session_" in source_session_id:
            node_type = source_session_id.rsplit("_session_", 1)[0]
        else:
            node_type = "chat"
        new_session_id = f"{node_type}_session_{uuid.uuid4().hex[:8]}"

        source_db_path = os.path.join(self.session_dir, f"{source_session_id}.db")
        if not os.path.exists(source_db_path):
            raise FileNotFoundError(f"Source session database not found: {source_session_id}")

        # Read source messages ordered by creation time
        with _open_sqlite(source_db_path) as src_conn:
            src_conn.execute("BEGIN")
            cursor = src_conn.cursor()
            cursor.execute(
                "SELECT id, session_id, message_data, created_at FROM agent_messages "
                "WHERE session_id = ? ORDER BY created_at, id",
                (source_session_id,),
            )
            rows = cursor.fetchall()
            hidden_through = HistoryArchive(src_conn, Path(source_db_path), source_session_id).hidden_through

        # Determine the truncation boundary
        user_turn_count = 0
        cutoff_index = len(rows)  # default: keep all

        for i, (_, _, message_data, _) in enumerate(rows):
            try:
                msg = json.loads(message_data)
            except (json.JSONDecodeError, TypeError):
                continue
            if msg.get("role") == "user":
                user_turn_count += 1
                if user_turn_count > up_to_user_turn:
                    # This user message starts the next turn beyond the requested range
                    cutoff_index = i
                    break

        # If include_assistant_response is False, cut right after the user turn's own message
        if not include_assistant_response and user_turn_count >= up_to_user_turn:
            # Walk backwards from cutoff to find the end of the user turn's user message
            target_count = 0
            for i, (_, _, message_data, _) in enumerate(rows):
                try:
                    msg = json.loads(message_data)
                except (json.JSONDecodeError, TypeError):
                    continue
                if msg.get("role") == "user":
                    target_count += 1
                    if target_count == up_to_user_turn:
                        # Include this user message, but nothing after it
                        cutoff_index = i + 1
                        break

        kept_rows = rows[:cutoff_index]
        if not kept_rows:
            raise ValueError(f"No messages to keep for turn {up_to_user_turn}")

        kept_message_ids = {row[0] for row in kept_rows}

        # Create the new session database
        new_db_path = os.path.join(self.session_dir, f"{new_session_id}.db")
        # ``DatusSQLiteSession`` for the same reason as in ``copy_session``:
        # the cached object is what every later caller gets from
        # ``get_session``, and it has to carry the Datus-owned methods.
        new_session = DatusSQLiteSession(session_id=new_session_id, db_path=new_db_path, create_tables=True)
        # Store in cache
        self._sessions[new_session_id] = new_session

        # Read turn_usage and message_structure rows for kept turns from source DB.
        # message_structure must be copied so that AdvancedSQLiteSession.get_items()
        # (which JOINs agent_messages with message_structure) returns the rewound history.
        turn_usage_rows: list = []
        structure_rows: list = []
        with _open_sqlite(source_db_path) as src_conn:
            cursor = src_conn.cursor()
            try:
                cursor.execute(
                    "SELECT branch_id, user_turn_number, requests, input_tokens, "
                    "output_tokens, total_tokens, input_tokens_details, "
                    "output_tokens_details, created_at "
                    "FROM turn_usage WHERE session_id = ? AND user_turn_number <= ?",
                    (source_session_id, up_to_user_turn),
                )
                turn_usage_rows = cursor.fetchall()
            except sqlite3.OperationalError:
                # turn_usage table may not exist in older databases
                pass

            try:
                cursor.execute(
                    "SELECT message_id, branch_id, message_type, sequence_number, "
                    "user_turn_number, branch_turn_number, tool_name, created_at "
                    "FROM message_structure WHERE session_id = ? ORDER BY sequence_number",
                    (source_session_id,),
                )
                structure_rows = [row for row in cursor.fetchall() if row[0] in kept_message_ids]
            except sqlite3.OperationalError:
                pass

            # The recorded title is the conversation's opening message, which a
            # rewind keeps by definition, so it stays correct for the new
            # session — and it is the only copy left once the source has been
            # compacted.
            meta_rows = self._read_session_meta(cursor, source_session_id)
            content_rows = self._read_message_contents(src_conn, source_session_id)
            content_rows = {
                message_id: parts for message_id, parts in content_rows.items() if message_id in kept_message_ids
            }

        # Insert session record, messages, message_structure, and turn_usage into the new DB.
        # Preserve agent_messages.id so message_structure.message_id references remain valid.
        with _open_sqlite(new_db_path) as new_conn:
            new_conn.execute(
                "INSERT OR IGNORE INTO agent_sessions (session_id) VALUES (?)",
                (new_session_id,),
            )
            for msg_id, _, message_data, created_at in kept_rows:
                new_conn.execute(
                    "INSERT INTO agent_messages (id, session_id, message_data, created_at) VALUES (?, ?, ?, ?)",
                    (msg_id, new_session_id, message_data, created_at),
                )
            for (
                message_id,
                branch_id,
                message_type,
                sequence_number,
                user_turn_number,
                branch_turn_number,
                tool_name,
                created_at,
            ) in structure_rows:
                new_conn.execute(
                    "INSERT INTO message_structure "
                    "(session_id, message_id, branch_id, message_type, sequence_number, "
                    "user_turn_number, branch_turn_number, tool_name, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        new_session_id,
                        message_id,
                        branch_id,
                        message_type,
                        sequence_number,
                        user_turn_number,
                        branch_turn_number,
                        tool_name,
                        created_at,
                    ),
                )
            for usage_row in turn_usage_rows:
                new_conn.execute(
                    "INSERT OR IGNORE INTO turn_usage "
                    "(session_id, branch_id, user_turn_number, requests, input_tokens, "
                    "output_tokens, total_tokens, input_tokens_details, "
                    "output_tokens_details, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (new_session_id, *usage_row),
                )
            self._write_session_meta(new_conn, new_session_id, meta_rows)
            if hidden_through:
                # The branch starts from copied model context, so its own
                # transcript inherits the visibility boundary, not the files.
                cutoff = min(hidden_through, max(kept_message_ids))
                HistoryArchive(new_conn, Path(new_db_path), new_session_id).write_segment([], cutoff)
            new_conn.execute(self._MESSAGE_CONTENTS_DDL)
            new_conn.executemany(
                "INSERT OR REPLACE INTO chat_message_contents VALUES (?, ?, ?)",
                [(new_session_id, message_id, json.dumps(parts)) for message_id, parts in content_rows.items()],
            )
            new_conn.commit()

        logger.info(
            f"Rewound session {source_session_id} to turn {up_to_user_turn} -> new session {new_session_id} "
            f"({len(kept_rows)} messages copied)"
        )
        return new_session_id

    def list_sessions_page(
        self,
        *,
        offset: int = 0,
        limit: Optional[int] = None,
        sort_by_modified: bool = False,
        agent_name: Optional[str] = None,
    ) -> tuple[list[str], int]:
        """List one page of matching session IDs alongside the exact matching total.

        Filters by *agent_name* before calling ``stat`` so unrelated agent files
        never pay a filesystem metadata lookup, and retains only the bounded
        top ``offset + limit`` entries when sorting by modification time.
        """
        offset = max(offset, 0)
        if not os.path.exists(self.session_dir):
            return [], 0

        if sort_by_modified:
            needed = offset + limit if limit is not None else None
            top: list[tuple[float, int, str]] = []
            total = 0
            try:
                with os.scandir(self.session_dir) as entries:
                    for index, entry in enumerate(entries):
                        name = entry.name
                        if not name.endswith(".db"):
                            continue
                        session_id = name[:-3]
                        if agent_name is not None and not session_matches_agent(session_id, agent_name):
                            continue
                        try:
                            mtime = entry.stat().st_mtime
                        except OSError:
                            continue
                        total += 1
                        if needed == 0:
                            continue
                        item = (mtime, -index, session_id)
                        if needed is None:
                            top.append(item)
                        elif len(top) < needed:
                            heapq.heappush(top, item)
                        elif item > top[0]:
                            heapq.heapreplace(top, item)
            except FileNotFoundError:
                return [], 0

            top.sort(reverse=True)
            page = top[offset : offset + limit] if limit is not None else top[offset:]
            return [sid for _, _, sid in page], total

        session_ids: list[str] = []
        total = 0
        try:
            with os.scandir(self.session_dir) as entries:
                for entry in entries:
                    name = entry.name
                    if not name.endswith(".db"):
                        continue
                    session_id = name[:-3]
                    if agent_name is not None and not session_matches_agent(session_id, agent_name):
                        continue
                    if total >= offset and (limit is None or len(session_ids) < limit):
                        session_ids.append(session_id)
                    total += 1
        except FileNotFoundError:
            return [], 0
        return session_ids, total

    def list_sessions(
        self,
        limit: int = None,
        sort_by_modified: bool = False,
        *,
        agent_name: Optional[str] = None,
    ) -> list[str]:
        """
        List available session IDs.

        Args:
            limit: Maximum number of sessions to return (None for all)
            sort_by_modified: If True, sort by file modification time (newest first). Defaults to False.
            agent_name: Optional agent prefix filter; matching is checked before calling stat.

        Returns:
            List of session IDs sorted by modification time (newest first) if sort_by_modified is True
        """
        if not sort_by_modified and limit is not None:
            if limit <= 0 or not os.path.exists(self.session_dir):
                return []
            session_ids: list[str] = []
            try:
                with os.scandir(self.session_dir) as entries:
                    for entry in entries:
                        name = entry.name
                        if not name.endswith(".db"):
                            continue
                        session_id = name[:-3]
                        if agent_name is not None and not session_matches_agent(session_id, agent_name):
                            continue
                        session_ids.append(session_id)
                        if len(session_ids) >= limit:
                            break
            except FileNotFoundError:
                return []
            return session_ids

        page, _ = self.list_sessions_page(
            limit=limit,
            sort_by_modified=sort_by_modified,
            agent_name=agent_name,
        )
        return page

    def session_exists(self, session_id: str) -> bool:
        """
        Check if a session exists and has actual data.

        Args:
            session_id: Session ID to check

        Returns:
            True if session exists and has data, False otherwise
        """
        self._validate_session_id(session_id)
        # Check if database file exists first (avoid listing all sessions)
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        if not os.path.exists(db_path):
            return False

        # Check if the session has actual data (messages or session record)
        try:
            with _open_sqlite(db_path) as conn:
                cursor = conn.cursor()

                # Check if session has any messages
                cursor.execute(
                    "SELECT COUNT(*) FROM agent_messages WHERE session_id = ?",
                    (session_id,),
                )
                message_count = cursor.fetchone()[0]

                if message_count > 0:
                    return True

                # Check if session has a record in agent_sessions
                cursor.execute(
                    "SELECT COUNT(*) FROM agent_sessions WHERE session_id = ?",
                    (session_id,),
                )
                session_count = cursor.fetchone()[0]

                return session_count > 0

        except Exception as e:
            logger.debug(f"Error checking session existence for {session_id}: {e}")
            return False

    def get_session_info(self, session_id: str, *, summary_only: bool = False) -> Dict[str, Any]:
        """
        Get information about a session.

        Args:
            session_id: Session ID to get info for
            summary_only: Omit the latest prompt and prompt timestamps for the session list.

        Returns:
            Dictionary with session information including timestamps, file size, etc.
        """
        self._validate_session_id(session_id)
        db_path = os.path.join(self.session_dir, f"{session_id}.db")

        try:
            stat = os.stat(db_path)
        except OSError:
            return {"exists": False}

        file_info = {
            "file_size": stat.st_size,
            "file_modified": stat.st_mtime,
            "file_modified_iso": to_utc_iso(stat.st_mtime),
        }

        # Get all session data from database in efficient queries
        try:
            with session_read_snapshot(db_path) as conn:
                read_stage("summary_sql")
                cursor = conn.cursor()

                # Get session metadata
                cursor.execute(
                    """
                    SELECT created_at, updated_at
                    FROM agent_sessions
                    WHERE session_id = ?
                    """,
                    (session_id,),
                )
                session_row = cursor.fetchone()

                if session_row:
                    session_metadata = {
                        "created_at": session_row[0],
                        "updated_at": session_row[1],
                    }
                else:
                    session_metadata = {}

                # Aggregate total_tokens from turn_usage table
                try:
                    cursor.execute(
                        "SELECT COALESCE(SUM(total_tokens), 0) FROM turn_usage WHERE session_id = ?",
                        (session_id,),
                    )
                    session_metadata["total_tokens"] = cursor.fetchone()[0]
                except sqlite3.OperationalError:
                    session_metadata["total_tokens"] = 0

                # Get message statistics in one query
                cursor.execute(
                    """
                    SELECT COUNT(*) as message_count, MAX(created_at) as latest_message_at
                    FROM agent_messages
                    WHERE session_id = ?
                    """,
                    (session_id,),
                )
                message_stats = cursor.fetchone()
                if message_stats:
                    session_metadata.update(
                        {
                            "message_count": message_stats[0] or 0,
                            "item_count": message_stats[0] or 0,  # Same as message_count
                            "latest_message_at": message_stats[1],
                        }
                    )

                # A major compact clears the history the message scan walks, so
                # on a compacted session it finds either no user rows at all or
                # a mid-conversation one that would silently retitle the chat.
                # The recorded title predates every rewrite and wins. Sessions
                # older than the table have none and keep the scanned value.
                # Guarded on its own: the handler below discards the whole
                # metadata dict, and a title is not worth losing a session's
                # timestamps and message count over.
                try:
                    labels = self._read_session_labels(conn, session_id)
                    recorded_title = labels.get(SESSION_TITLE_KEY)
                    session_metadata["display_name"] = labels.get(SESSION_DISPLAY_NAME_KEY)
                except sqlite3.Error as exc:
                    logger.debug("Could not read the title of session %s: %s", session_id, exc)
                    recorded_title = None

                if not summary_only or not recorded_title:
                    session_metadata.update(self._user_message_details(conn, session_id, summary_only))
                if recorded_title:
                    session_metadata["first_user_message"] = recorded_title

        except Exception as e:
            logger.debug(f"Could not get session metadata for {session_id}: {e}")
            # Return basic info even if database query fails
            session_metadata = {"total_tokens": 0, "message_count": 0, "item_count": 0}

        # Normalize SQLite naive timestamps (UTC) to ISO-8601 with 'Z' suffix.
        for key in (
            "created_at",
            "updated_at",
            "latest_message_at",
            "latest_user_message_at",
            "first_user_message_at",
        ):
            if key in session_metadata and session_metadata[key]:
                session_metadata[key] = to_utc_iso(session_metadata[key])

        return {
            "exists": True,
            "session_id": session_id,
            "db_path": db_path,
            **file_info,
            **session_metadata,
        }

    @staticmethod
    def _user_message_details(conn: sqlite3.Connection, session_id: str, summary_only: bool) -> dict:
        # SQLite timestamps can tie within a turn. Sort small keys, not tool
        # bodies, and fetch only until the first user prompt from each end.
        rows = conn.execute(
            "SELECT id, created_at FROM agent_messages WHERE session_id=? ORDER BY created_at, id",
            (session_id,),
        )

        def prompt(entries: Iterator[tuple[int, str]]) -> tuple[str | None, str | None]:
            for row_id, created_at in entries:
                (raw,) = conn.execute(
                    "SELECT message_data FROM agent_messages WHERE session_id=? AND id=?", (session_id, row_id)
                ).fetchone()
                try:
                    message = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    continue
                if isinstance(message, dict) and message.get("role") == "user":
                    return extract_user_input(message.get("content", "")), created_at
            return None, None

        keys = None if summary_only else rows.fetchall()
        first, first_at = prompt(rows if keys is None else iter(keys))
        details = {"first_user_message": first[:MAX_SESSION_TITLE_CHARS] if first is not None else None}
        if keys is not None:
            latest, latest_at = prompt(reversed(keys))
            details.update(first_user_message_at=first_at, latest_user_message=latest, latest_user_message_at=latest_at)
        return details

    def _read_session_labels(self, conn: sqlite3.Connection, session_id: str) -> dict[str, str]:
        """Read both labels in the same connection and query when listing a page."""
        if not self._table_exists(conn, "session_meta"):
            return {}
        rows = conn.execute(
            "SELECT key, value FROM session_meta WHERE session_id = ? AND key IN (?, ?)",
            (session_id, SESSION_TITLE_KEY, SESSION_DISPLAY_NAME_KEY),
        )
        return {key: value.strip() for key, value in rows if value and value.strip()}

    @staticmethod
    def _read_session_meta(cursor: sqlite3.Cursor, session_id: str) -> list:
        """Read the metadata a derived session may inherit, or none for a database without it.

        Restricted to :data:`DERIVED_SESSION_META_KEYS`: a copy or a rewind
        produces a session with different history, so every reading that
        describes the source's history has to be left behind rather than
        carried over. New keys opt in there deliberately.
        """
        try:
            placeholders = ", ".join("?" * len(DERIVED_SESSION_META_KEYS))
            cursor.execute(
                f"SELECT key, value FROM session_meta WHERE session_id = ? AND key IN ({placeholders})",
                (session_id, *DERIVED_SESSION_META_KEYS),
            )
            return cursor.fetchall()
        except sqlite3.OperationalError:
            return []

    @staticmethod
    def _write_session_meta(conn: sqlite3.Connection, session_id: str, rows: list) -> None:
        """Attach metadata rows read from a source session to a derived one."""
        if not rows:
            return
        conn.execute(SESSION_META_TABLE)
        conn.executemany(
            "INSERT OR IGNORE INTO session_meta (session_id, key, value) VALUES (?, ?, ?)",
            [(session_id, *row) for row in rows],
        )

    def has_display_name(self, session_id: str) -> bool:
        """Check for a name before spending a model call. Propagate read errors to skip generation."""
        self._validate_session_id(session_id)
        path = Path(self.session_dir, f"{session_id}.db")
        if not path.is_file():
            return False
        with session_read_snapshot(path) as conn:
            return SESSION_DISPLAY_NAME_KEY in self._read_session_labels(conn, session_id)

    def rename_session(self, session_id: str, display_name: str, *, generated: bool = False) -> bool:
        """Manual names always win, including a rename while title generation is in flight."""
        self._validate_session_id(session_id)
        path = Path(self.session_dir, f"{session_id}.db")
        if not path.is_file():
            return False

        # Never recreate a session deleted between the existence check and open.
        uri = path.absolute().as_uri() + "?mode=rw"
        with closing(sqlite3.connect(uri, uri=True)) as conn, conn:  # noqa: TID251
            if not conn.execute("SELECT 1 FROM agent_sessions WHERE session_id = ?", (session_id,)).fetchone():
                return False

            version = conn.execute("PRAGMA data_version").fetchone()
            before = path.stat()
            if generated:
                if not self._table_exists(conn, "session_meta"):
                    return False
                inserted = conn.execute(
                    "INSERT OR IGNORE INTO session_meta (session_id, key, value) "
                    "SELECT session_id, ?, ? FROM session_meta WHERE session_id = ? AND key = ?",
                    (SESSION_DISPLAY_NAME_KEY, display_name, session_id, SESSION_TITLE_KEY),
                )
                if not inserted.rowcount:
                    return False
            else:
                self._upsert_meta(conn, session_id, SESSION_DISPLAY_NAME_KEY, display_name)
            conn.commit()
            if conn.execute("PRAGMA data_version").fetchone() != version:
                return True

        # Pagination sorts files by mtime before reading the page. A rename is
        # not a chat turn. Skip replacement files and concurrent commits.
        after = path.stat()
        if before.st_ino == after.st_ino and before.st_mtime_ns != after.st_mtime_ns:
            os.utime(path, ns=(after.st_atime_ns, before.st_mtime_ns))
        return True

    @staticmethod
    def _upsert_meta(conn: sqlite3.Connection, session_id: str, key: str, value: str) -> None:
        conn.execute(SESSION_META_TABLE)
        conn.execute(
            "INSERT INTO session_meta (session_id, key, value) VALUES (?, ?, ?) "
            "ON CONFLICT(session_id, key) DO UPDATE SET value = excluded.value",
            (session_id, key, value),
        )

    def save_session_meta(self, session_id: str, key: str, value: str) -> None:
        """Upsert one metadata value beside the session's history.

        Never creates the database, matching :meth:`save_context_state`:
        ``sqlite3.connect`` would materialise an empty file that
        ``list_sessions`` then reports as a session. A caller writing before
        the first message is expected to write again once the session exists.
        Write failures are logged rather than raised — metadata is auxiliary
        to whatever the caller was actually doing.
        """
        self._validate_session_id(session_id)
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        if not os.path.exists(db_path):
            return
        try:
            with _open_sqlite(db_path) as conn:
                self._upsert_meta(conn, session_id, key, value)
        except sqlite3.Error as exc:
            logger.warning("Failed to save session meta %r for %s: %s", key, session_id, exc)

    def load_session_meta(
        self, session_id: str, key: str, *, read_conn: sqlite3.Connection | None = None
    ) -> Optional[str]:
        """Read one metadata value, or ``None`` when it was never written."""
        self._validate_session_id(session_id)
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        if read_conn is None and not os.path.exists(db_path):
            return None
        try:
            with session_read_snapshot(db_path, read_conn) as conn:
                if not self._table_exists(conn, "session_meta"):
                    return None
                row = conn.execute(
                    "SELECT value FROM session_meta WHERE session_id = ? AND key = ?",
                    (session_id, key),
                ).fetchone()
        except sqlite3.Error as exc:
            logger.warning("Failed to read session meta %r for %s: %s", key, session_id, exc)
            return None
        return row[0] if row else None

    def get_usage_revision(self, session_id: str) -> SessionUsageRevision:
        """Identify changes to a session database, including uncheckpointed WAL writes."""
        self._validate_session_id(session_id)
        db_path = Path(self.session_dir, f"{session_id}.db")

        def revision(path: Path) -> tuple[int, int, int] | None:
            try:
                stat = path.stat()
            except FileNotFoundError:
                return None
            return stat.st_ino, stat.st_size, stat.st_mtime_ns

        return revision(db_path), revision(db_path.with_suffix(".db-wal"))

    def get_detailed_usage(self, session_id: str, *, wait_for_lock: bool = True) -> Dict[str, Any]:
        """Query turn_usage table and return aggregated + per-turn token usage.

        When a mid-turn ``running_turn_usage`` snapshot exists (populated by
        :class:`TokenUsageHook` after each LLM call), its cumulative counters
        are folded into ``total`` so consumers (CLI status bar, resume) see a
        live view of the in-progress turn. The raw snapshot is also surfaced
        as the ``"running"`` field for callers that need to distinguish
        persisted turns from the in-flight delta.

        A polling caller can opt out of SQLite's busy wait. Read errors then
        propagate so the caller can keep its last value and try on the next
        poll. A missing usage table still represents an empty history.
        """
        self._validate_session_id(session_id)
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        empty_result = {
            "total": {
                "requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cached_tokens": 0,
                "cache_write_tokens": 0,
            },
            "turns": [],
            "turn_count": 0,
            "running": None,
        }
        if not os.path.exists(db_path):
            return empty_result

        total = {
            "requests": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
            "cache_write_tokens": 0,
        }
        turns: List[Dict[str, Any]] = []

        try:
            connection = sqlite3.connect(db_path, timeout=5.0 if wait_for_lock else 0.0)  # noqa: TID251
        except sqlite3.OperationalError:
            if not wait_for_lock:
                raise
            return empty_result

        with closing(connection) as conn:
            # Read the ledger and live snapshot from the same SQLite revision.
            conn.execute("BEGIN")
            try:
                rows = conn.execute(
                    "SELECT user_turn_number, requests, input_tokens, output_tokens, "
                    "total_tokens, input_tokens_details, output_tokens_details, created_at "
                    "FROM turn_usage WHERE session_id = ? ORDER BY user_turn_number",
                    (session_id,),
                ).fetchall()
            except sqlite3.OperationalError as exc:
                if not wait_for_lock and not str(exc).startswith("no such table:"):
                    raise
                logger.debug(f"turn_usage table not found for session {session_id}")
                rows = []
            running = self._read_running_turn_usage(db_path, wait_for_lock=wait_for_lock, connection=conn)

        for turn_number, requests, inp, out, tot, inp_details, out_details, created_at in rows:
            total["requests"] += requests or 0
            total["input_tokens"] += inp or 0
            total["output_tokens"] += out or 0
            total["total_tokens"] += tot or 0

            # Parse JSON detail fields
            inp_detail_dict = {}
            out_detail_dict = {}
            if inp_details:
                try:
                    inp_detail_dict = json.loads(inp_details)
                except (json.JSONDecodeError, TypeError):
                    pass
            if out_details:
                try:
                    out_detail_dict = json.loads(out_details)
                except (json.JSONDecodeError, TypeError):
                    pass

            cached = inp_detail_dict.get("cached_tokens", 0)
            total["cached_tokens"] += cached or 0
            cache_write = inp_detail_dict.get("cache_write_tokens", 0)
            total["cache_write_tokens"] += cache_write or 0

            turns.append(
                {
                    "turn_number": turn_number,
                    "requests": requests or 0,
                    "input_tokens": inp or 0,
                    "output_tokens": out or 0,
                    "total_tokens": tot or 0,
                    "input_tokens_details": inp_detail_dict,
                    "output_tokens_details": out_detail_dict,
                    "created_at": to_utc_iso(created_at),
                }
            )

        if running is not None:
            cumulative = running.get("cumulative") or {}
            total["requests"] += int(cumulative.get("requests", 0) or 0)
            total["input_tokens"] += int(cumulative.get("input_tokens", 0) or 0)
            total["output_tokens"] += int(cumulative.get("output_tokens", 0) or 0)
            total["total_tokens"] += int(cumulative.get("total_tokens", 0) or 0)
            total["cached_tokens"] += int(cumulative.get("cached_tokens", 0) or 0)
            total["cache_write_tokens"] += int(cumulative.get("cache_write_tokens", 0) or 0)

        return {"total": total, "turns": turns, "turn_count": len(turns), "running": running}

    # ------------------------------------------------------------------
    # Mid-turn (running) usage snapshot
    # ------------------------------------------------------------------

    _RUNNING_TURN_USAGE_DDL = (
        "CREATE TABLE IF NOT EXISTS running_turn_usage ("
        "session_id TEXT PRIMARY KEY, "
        "user_turn_number INTEGER, "
        "cumulative_json TEXT, "
        "context_length INTEGER, "
        "updated_at TIMESTAMP"
        ")"
    )

    def upsert_running_turn_usage(
        self,
        session_id: str,
        user_turn_number: int,
        cumulative: Dict[str, Any],
        context_length: int,
    ) -> None:
        """Persist the in-progress turn's cumulative usage to the session DB.

        Called by :class:`TokenUsageHook` after each LLM call so that resume
        and the CLI status bar can observe partial progress without waiting
        for the turn to finish. Uses ``INSERT OR REPLACE`` keyed by
        ``session_id`` — only the latest snapshot is retained.
        """
        self._validate_session_id(session_id)
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        # The session DB is created by AdvancedSQLiteSession on first use; if
        # it does not exist yet (early hook fires before any SDK write), skip
        # silently — the snapshot will be written on the next call.
        if not os.path.exists(db_path):
            return
        payload = json.dumps(cumulative or {}, ensure_ascii=False)
        try:
            with _open_sqlite(db_path) as conn:
                conn.execute(self._RUNNING_TURN_USAGE_DDL)
                conn.execute(
                    "INSERT OR REPLACE INTO running_turn_usage "
                    "(session_id, user_turn_number, cumulative_json, context_length, updated_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        session_id,
                        int(user_turn_number or 0),
                        payload,
                        int(context_length or 0),
                        datetime.now(timezone.utc),
                    ),
                )
                conn.commit()
        except sqlite3.OperationalError as exc:
            logger.debug(f"upsert_running_turn_usage failed for {session_id}: {exc}")

    def get_running_turn_usage(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Return the in-progress turn snapshot, or ``None`` when absent."""
        self._validate_session_id(session_id)
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        return self._read_running_turn_usage(db_path)

    def clear_running_turn_usage(self, session_id: str, *, unowned_only: bool = False) -> None:
        """Drop the in-progress snapshot, typically right after the SDK's
        ``store_run_usage`` commits the persisted ``turn_usage`` row so we
        don't double-count the turn. Native runs clear their own snapshots as
        part of committing usage and leave them available if that write fails.
        """
        self._validate_session_id(session_id)
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        if not os.path.exists(db_path):
            return
        try:
            with _open_sqlite(db_path) as conn:
                conn.execute(self._RUNNING_TURN_USAGE_DDL)
                if unowned_only:
                    conn.execute(
                        "DELETE FROM running_turn_usage WHERE session_id = ? AND "
                        "CASE WHEN json_valid(cumulative_json) THEN json_extract(cumulative_json, '$._run_id') END IS NULL",
                        (session_id,),
                    )
                else:
                    conn.execute("DELETE FROM running_turn_usage WHERE session_id = ?", (session_id,))
                conn.commit()
        except sqlite3.OperationalError as exc:
            logger.debug(f"clear_running_turn_usage failed for {session_id}: {exc}")

    def _read_running_turn_usage(
        self, db_path: str, *, wait_for_lock: bool = True, connection: sqlite3.Connection | None = None
    ) -> Optional[Dict[str, Any]]:
        if connection is None and not os.path.exists(db_path):
            return None
        try:
            with (
                nullcontext(connection)
                if connection is not None
                else closing(sqlite3.connect(db_path, timeout=5.0 if wait_for_lock else 0.0))  # noqa: TID251
            ) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT user_turn_number, cumulative_json, context_length, updated_at "
                    "FROM running_turn_usage WHERE session_id = ?",
                    (os.path.splitext(os.path.basename(db_path))[0],),
                )
                row = cursor.fetchone()
        except sqlite3.OperationalError as exc:
            if not wait_for_lock and not str(exc).startswith("no such table:"):
                raise
            return None
        if not row:
            return None
        turn_number, cumulative_json, context_length, updated_at = row
        try:
            cumulative = json.loads(cumulative_json) if cumulative_json else {}
        except (json.JSONDecodeError, TypeError):
            cumulative = {}
        if isinstance(cumulative, dict):
            cumulative.pop("_run_id", None)
        return {
            "user_turn_number": int(turn_number or 0),
            "cumulative": cumulative,
            "context_length": int(context_length or 0),
            "updated_at": to_utc_iso(updated_at) if updated_at else None,
        }

    # ------------------------------------------------------------------
    # Per-user-turn @-context (table/metric/sql/knowledge references)
    # ------------------------------------------------------------------
    #
    # The SDK's ``agent_messages`` table only stores the enhanced prompt text,
    # from which structured @-references can't be recovered. This side table —
    # written by the API layer once a turn is persisted, never read back into
    # the LLM — lets ``get_history`` echo the exact references a user attached
    # so the front-end can re-render them. Keyed by ``user_turn_number`` (the
    # SDK's canonical per-turn id) so it survives gaps (turns with no refs).

    _USER_MESSAGE_CONTEXT_DDL = (
        "CREATE TABLE IF NOT EXISTS user_message_context ("
        "session_id TEXT NOT NULL, "
        "user_turn_number INTEGER NOT NULL, "
        "context_json TEXT NOT NULL, "
        "created_at TIMESTAMP, "
        "PRIMARY KEY (session_id, user_turn_number)"
        ")"
    )

    _MESSAGE_CONTENTS_DDL = (
        "CREATE TABLE IF NOT EXISTS chat_message_contents ("
        "session_id TEXT NOT NULL, message_id INTEGER NOT NULL, contents_json TEXT NOT NULL, "
        "PRIMARY KEY (session_id, message_id))"
    )

    def get_max_message_id(self, session_id: str) -> int:
        self._validate_session_id(session_id)
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        if not os.path.isfile(db_path):
            return 0
        with _open_sqlite(db_path) as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(id), 0) FROM agent_messages WHERE session_id = ?", (session_id,)
            ).fetchone()
            return int(row[0])

    def save_message_contents(self, session_id: str, contents: Dict[str, dict], previous_message_id: int = 0) -> None:
        """Save structured user content and streamed tool results outside model input.

        Tool results match persisted result rows by call ID. Nested results are
        attached to the outer task result so existing copy/rewind/rollback
        handling for chat_message_contents preserves the entire task's display.
        """
        self._validate_session_id(session_id)
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        if not os.path.isfile(db_path):
            return
        with _open_sqlite(db_path) as conn:
            conn.execute(self._MESSAGE_CONTENTS_DDL)
            conn.execute("BEGIN IMMEDIATE")
            archive = HistoryArchive(conn, Path(db_path), session_id)
            if archive.hidden_through:
                rows = [
                    (row_id, raw) for row_id, raw, _, _ in archive.rows(previous_message_id + 1, archive.snapshot())
                ]
            else:
                rows = conn.execute(
                    "SELECT id, message_data FROM agent_messages WHERE session_id = ? AND id > ? ORDER BY id",
                    (session_id, previous_message_id),
                ).fetchall()
            records = [record for record in contents.values() if record.get("persist", True)]
            pending = [
                record for record in records if not record.get("tool_call_id") and "assistant_text" not in record
            ]
            assistant_records = [record for record in records if "assistant_text" in record]
            tools = {record["tool_call_id"]: record for record in records if record.get("tool_call_id")}
            result_rows: Dict[str, int] = {}
            persisted: Dict[int, list] = {}
            last_user_message_id = None
            for message_id, raw in rows:
                message = json.loads(raw)
                if message.get("type") in ("function_call", "function_call_output") and message.get("call_id"):
                    result_rows[message["call_id"]] = message_id
                blocks = message.get("content")
                if isinstance(blocks, list):
                    for block in blocks:
                        if (
                            isinstance(block, dict)
                            and block.get("type")
                            in ("tool_use", "tool_result", "web_search_tool_result", "web_fetch_tool_result")
                            and (block.get("tool_use_id") or block.get("id"))
                        ):
                            result_rows[block.get("tool_use_id") or block["id"]] = message_id
                if message.get("role") != "user":
                    continue
                last_user_message_id = message_id
                text = extract_user_input(message.get("content", "")).strip()
                for index, record in enumerate(pending):
                    if record["text"].strip() == text:
                        persisted[message_id] = list(record["parts"])
                        pending.pop(index)
                        break
            claimed_assistant_ids = set()
            for record in reversed(assistant_records):
                # Model completions trim text; SDK history retains surrounding whitespace.
                assistant_text = record["assistant_text"].strip()
                for message_id, raw in reversed(rows):
                    message = json.loads(raw)
                    blocks = assistant_text_blocks(message.get("content", ""))
                    if (
                        message_id not in claimed_assistant_ids
                        and message.get("role") == "assistant"
                        and assistant_text in {"\n".join(blocks).strip(), *(text.strip() for text in blocks)}
                    ):
                        parts = []
                        for part in record["parts"]:
                            payload = part.get("payload", {})
                            if (
                                part.get("type") == "node-response"
                                and not payload.get("deferred")
                                and isinstance(payload.get("content"), list)
                            ):
                                content = merge_assistant_response(blocks, assistant_text, payload["content"])
                                part = {**part, "payload": {**payload, "content": content}}
                            parts.append(part)
                        persisted.setdefault(message_id, []).extend(parts)
                        claimed_assistant_ids.add(message_id)
                        break
            for call_id, record in tools.items():
                owner = call_id
                seen = set()
                while owner not in result_rows and owner in tools and owner not in seen:
                    seen.add(owner)
                    owner = tools[owner].get("parent_action_id")
                if owner in result_rows:
                    persisted.setdefault(result_rows[owner], []).extend(record["parts"])
                elif last_user_message_id is not None and any(
                    part.get("type") == "call-tool" and part.get("payload", {}).get("preview")
                    for part in record["parts"]
                ):
                    # The SDK may not save a pending tool call before interruption.
                    # Anchor its display-only review to this turn's user message;
                    # history replays it as an assistant card, never as user input.
                    persisted.setdefault(last_user_message_id, []).extend(record["parts"])
            conn.executemany(
                "INSERT OR REPLACE INTO chat_message_contents VALUES (?, ?, ?)",
                [
                    (session_id, message_id, json.dumps(parts, ensure_ascii=False))
                    for message_id, parts in persisted.items()
                ],
            )

    def get_tool_result_contents(self, session_id: str, **window) -> Dict[str, dict]:
        return self._get_tool_display_contents(session_id, "call-tool-result", **window)

    def get_tool_call_contents(self, session_id: str, **window) -> Dict[str, dict]:
        return self._get_tool_display_contents(session_id, "call-tool", **window)

    def get_node_response_contents(self, session_id: str, **window) -> Dict[str, dict]:
        return self._get_tool_display_contents(session_id, "node-response", key_field="parent_action_id", **window)

    def _get_tool_display_contents(
        self,
        session_id: str,
        content_type: str,
        *,
        min_id: Optional[int] = None,
        max_id: Optional[int] = None,
        key_field: str = "callToolId",
        read_conn: sqlite3.Connection | None = None,
    ) -> Dict[str, dict]:
        """Only replay display content whose owning model message still exists."""
        self._validate_session_id(session_id)
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        if read_conn is None and not os.path.isfile(db_path):
            return {}
        with session_read_snapshot(db_path, read_conn) as conn:
            try:
                archive = HistoryArchive(conn, Path(db_path), session_id)
                if archive.hidden_through:
                    first, last = min_id or 1, max_id if max_id is not None else archive.snapshot()
                    candidates = conn.execute(
                        "SELECT message_id,contents_json FROM chat_message_contents "
                        "WHERE session_id=? AND message_id BETWEEN ? AND ? ORDER BY message_id",
                        (session_id, first, last),
                    ).fetchall()
                    if not candidates:
                        return {}
                    visible_ids = {r[0] for r in archive.rows(candidates[0][0], candidates[-1][0])}
                    rows = [(raw,) for message_id, raw in candidates if message_id in visible_ids]
                else:
                    rows = conn.execute(
                        "SELECT c.contents_json FROM chat_message_contents c "
                        "JOIN agent_messages m ON m.id = c.message_id AND m.session_id = c.session_id "
                        "WHERE c.session_id = ? AND (? IS NULL OR c.message_id >= ?) "
                        "AND (? IS NULL OR c.message_id <= ?) ORDER BY c.message_id",
                        (session_id, min_id, min_id, max_id, max_id),
                    ).fetchall()
            except sqlite3.OperationalError:
                return {}
        results = {}
        for (raw,) in rows:
            try:
                parts = json.loads(raw)
            except (json.JSONDecodeError, TypeError, UnicodeDecodeError):
                continue
            if not isinstance(parts, list):
                continue
            for part in parts:
                if not isinstance(part, dict) or part.get("type") != content_type:
                    continue
                payload = part.get("payload")
                if not isinstance(payload, dict):
                    continue
                call_id = payload.get(key_field)
                if isinstance(call_id, str) and call_id:
                    results[call_id] = payload
        return results

    @staticmethod
    def _read_message_contents(
        conn, session_id: str, *, min_id: Optional[int] = None, max_id: Optional[int] = None
    ) -> Dict[int, list]:
        try:
            rows = conn.execute(
                "SELECT message_id, contents_json FROM chat_message_contents WHERE session_id = ? "
                "AND (? IS NULL OR message_id >= ?) AND (? IS NULL OR message_id <= ?)",
                (session_id, min_id, min_id, max_id, max_id),
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
        return {message_id: json.loads(parts) for message_id, parts in rows}

    def get_max_user_turn_number(self, session_id: str) -> int:
        """Return the highest ``user_turn_number`` recorded, or 0 when none/no DB.

        ``user_turn_number`` is session-global and monotonic (assigned by the
        SDK across every branch), so callers use it to detect whether a run
        actually persisted a new user turn. Captured before a run and compared
        after — see :meth:`save_user_message_context`.
        """
        self._validate_session_id(session_id)
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        if not os.path.exists(db_path):
            return 0
        try:
            with _open_sqlite(db_path) as conn:
                row = conn.execute(
                    "SELECT MAX(user_turn_number) FROM message_structure WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
        except sqlite3.OperationalError:
            return 0
        return int(row[0]) if row and row[0] is not None else 0

    def save_user_message_context(
        self, session_id: str, context: Dict[str, Any], previous_turn_number: int = -1
    ) -> None:
        """Persist a turn's @-context against its ``user_turn_number``.

        Call after the turn's user message is persisted by the SDK. The turn is
        resolved as ``MAX(user_turn_number)``. ``previous_turn_number`` is the
        value captured *before* the run: the write only happens when the new max
        strictly exceeds it, so a run that persisted no new user turn (e.g. a
        node type that emits no user message, or a failed/cancelled turn) can
        never mis-attach this run's context onto the previous turn's bubble.

        ``user_turn_number`` is session-global monotonic, so a bare ``MAX`` is
        the right turn even across rewind/fork branches — no ``branch_id``
        filter is needed. No-op when *context* is empty or the session DB /
        turn isn't there yet.
        """
        if not context:
            return
        self._validate_session_id(session_id)
        db_path = os.path.join(self.session_dir, f"{session_id}.db")
        if not os.path.exists(db_path):
            return
        payload = json.dumps(context, ensure_ascii=False)
        try:
            with _open_sqlite(db_path) as conn:
                row = conn.execute(
                    "SELECT MAX(user_turn_number) FROM message_structure WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                turn_number = row[0] if row else None
                if turn_number is None or int(turn_number) <= previous_turn_number:
                    # No new user turn was persisted this run — don't attach.
                    return
                conn.execute(self._USER_MESSAGE_CONTEXT_DDL)
                conn.execute(
                    "INSERT OR REPLACE INTO user_message_context "
                    "(session_id, user_turn_number, context_json, created_at) VALUES (?, ?, ?, ?)",
                    (session_id, int(turn_number), payload, datetime.now(timezone.utc)),
                )
                conn.commit()
        except sqlite3.OperationalError as exc:
            logger.debug(f"save_user_message_context failed for {session_id}: {exc}")

    @staticmethod
    def _read_user_message_context(conn: sqlite3.Connection, session_id: str) -> Dict[int, Dict[str, Any]]:
        """Return ``{user_turn_number: context_dict}`` for a session, ``{}`` if absent."""
        try:
            rows = conn.execute(
                "SELECT user_turn_number, context_json FROM user_message_context WHERE session_id = ?",
                (session_id,),
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
        result: Dict[int, Dict[str, Any]] = {}
        for turn_number, context_json in rows:
            try:
                result[int(turn_number)] = json.loads(context_json) if context_json else {}
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
        return result

    @staticmethod
    def _read_message_turn_map(conn: sqlite3.Connection, session_id: str) -> Dict[int, int]:
        """Return ``{agent_messages.id: user_turn_number}`` from message_structure."""
        try:
            rows = conn.execute(
                "SELECT message_id, user_turn_number FROM message_structure WHERE session_id = ?",
                (session_id,),
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
        return {int(mid): int(turn) for mid, turn in rows if mid is not None and turn is not None}

    @staticmethod
    def _parse_final_output(actions: List[ActionHistory], current_assistant_group: Dict) -> Optional[ActionHistory]:
        """Try to parse sql/output from the last assistant action's messages and update assistant group.

        Searches *actions* in reverse for the last ASSISTANT action and attempts
        to extract structured JSON (sql/output).  When JSON extraction fails
        (e.g. chat agent producing plain markdown), the raw text is used as
        ``content`` so it can be rendered as markdown during resume.
        """
        # Find last assistant action (may not be the very last action)
        last_assistant = None
        for action in reversed(actions):
            if action.role == ActionRole.ASSISTANT:
                last_assistant = action
                break

        if not last_assistant or not last_assistant.messages:
            return None

        provenance = last_assistant.input if isinstance(last_assistant.input, dict) else {}
        if provenance.get("_defer_model_output") and isinstance(provenance.get("_response_content"), list):
            current_assistant_group["content"] = "\n".join(
                part["payload"]["content"]
                for part in provenance["_response_content"]
                if part.get("type") in ("markdown", "error")
            )
            return None

        result_json = llm_result2json(last_assistant.messages)
        if isinstance(result_json, str):
            # Plain string output — use directly as content
            current_assistant_group["content"] = result_json
            return None
        if isinstance(result_json, dict) and (
            "sql" in result_json or "output" in result_json or "response" in result_json
        ):
            output = {}
            if "sql" in result_json:
                output["sql"] = result_json["sql"]
            # Treat "response" as alias for "output" (prefer "response" if present)
            content_value = result_json.get("response") or result_json.get("output", "")
            output["response"] = content_value
            current_assistant_group["content"] = content_value
            current_assistant_group["sql"] = result_json.get("sql", "")
            # Create final action
            final_action = ActionHistory.create_action(
                role=ActionRole.ASSISTANT,
                action_type="chat_response",
                messages="Chat interaction completed successfully",
                input_data={},
                output_data=output,
                status=ActionStatus.SUCCESS,
            )
            final_action.action_id = f"{last_assistant.action_id}_final"
            return final_action

        # Non-JSON output (e.g. chat agent markdown) — use raw text as content
        current_assistant_group["content"] = last_assistant.messages
        return None

    def get_session_messages(
        self,
        session_id: str,
        *,
        min_id: Optional[int] = None,
        max_id: Optional[int] = None,
        include_archive: bool = False,
        read_conn: sqlite3.Connection | None = None,
    ) -> List[Dict]:
        """
        Read session messages, aggregating consecutive assistant messages.

        Studio includes the archive. Model-view consumers such as CLI rewind
        keep selecting turns from the SQLite rows they can branch from.

        Args:
            session_id: Session ID to load messages from

        Returns:
            List of message dictionaries with role, content, timestamp, SQL, and progress
        """
        messages = []

        # Validate session_id to prevent path traversal
        if not self._SESSION_ID_RE.fullmatch(session_id):
            logger.warning(f"Invalid session_id format (potential path traversal): {session_id}")
            return messages

        # Build path with pathlib and resolve to absolute path
        sessions_dir = Path(self.session_dir)
        db_path = (sessions_dir / f"{session_id}.db").resolve()

        # Ensure resolved path is within sessions directory
        try:
            db_path.relative_to(sessions_dir.resolve())
        except ValueError:
            logger.warning(f"Session path outside of sessions directory (path traversal attempt): {db_path}")
            return messages

        if read_conn is None and not db_path.exists():
            logger.warning(f"Session database not found: {db_path}")
            return messages

        try:
            with session_read_snapshot(db_path, read_conn) as conn:
                archive = HistoryArchive(conn, db_path, session_id) if include_archive else None
                indexed_children: dict[tuple[int, str], str] = {}
                if archive and archive.hidden_through:
                    first, last = min_id or 1, max_id if max_id is not None else archive.snapshot()
                    history_rows = list(archive.rows(first, last))
                    indexed_children = archive.indexed_task_children(first, last)
                    rows = [(row_id, raw, timestamp) for row_id, raw, timestamp, _ in history_rows]
                    turn_map = {row_id: turn for row_id, _, _, turn in history_rows if turn is not None}
                else:
                    conditions = ["session_id = ?"]
                    params = [session_id]
                    if min_id is not None:
                        conditions.append("id >= ?")
                        params.append(min_id)
                    if max_id is not None:
                        conditions.append("id <= ?")
                        params.append(max_id)
                    rows = conn.execute(
                        "SELECT id, message_data, created_at FROM agent_messages WHERE "
                        + " AND ".join(conditions)
                        + " ORDER BY created_at, id",
                        params,
                    ).fetchall()
                    turn_map = self._read_message_turn_map(conn, session_id)

                # Reattach the saved @-context using the original SDK turn
                # number, including when the message now lives in an archive.
                context_map = self._read_user_message_context(conn, session_id)
                content_map = self._read_message_contents(conn, session_id, min_id=min_id, max_id=max_id)

                read_stage("parse")
                # Aggregate consecutive assistant messages
                current_assistant_group = None
                assistant_progress = []
                current_actions = []  # Collect ActionHistory objects for detailed view

                for row_id, message_data, created_at in rows:
                    # Normalize SQLite naive UTC timestamp for outward-facing fields.
                    created_at_iso = to_utc_iso(created_at)
                    try:
                        message_json = json.loads(message_data)
                        role = message_json.get("role", "")
                        msg_type = message_json.get("type", "")

                        # Handle user messages
                        if role == "user":
                            raw_user_content = message_json.get("content", "")
                            # Claude-native format carries tool RESULTS as user
                            # messages with ``tool_result`` blocks. Those are not
                            # real user turns: pair each with its in-flight
                            # tool_use action (so the resumed transcript shows the
                            # tool output) and do NOT flush/emit a user bubble —
                            # otherwise every tool round splits the assistant
                            # group and renders an empty user message.
                            if isinstance(raw_user_content, list):
                                tool_results = [
                                    b
                                    for b in raw_user_content
                                    if isinstance(b, dict) and b.get("type") == "tool_result"
                                ]
                                has_user_text = any(
                                    isinstance(b, dict) and b.get("type") in ("text", "input_text", "output_text")
                                    for b in raw_user_content
                                )
                                if tool_results and not has_user_text:
                                    for tr in tool_results:
                                        self._attach_native_tool_result(
                                            current_actions,
                                            tr.get("tool_use_id"),
                                            tr.get("content"),
                                            created_at,
                                            indexed_child_session_id=indexed_children.get(
                                                (row_id, tr.get("tool_use_id"))
                                            ),
                                        )
                                    continue
                            # Before adding user message, flush any pending assistant group
                            if current_assistant_group:
                                final_action = self._parse_final_output(current_actions, current_assistant_group)
                                if final_action:
                                    current_actions.append(final_action)

                                # Add collected actions and progress to the assistant group
                                if current_actions:
                                    current_assistant_group["actions"] = current_actions.copy()
                                if assistant_progress:
                                    current_assistant_group["progress_messages"] = assistant_progress.copy()

                                messages.append(current_assistant_group)
                                current_assistant_group = None
                                assistant_progress = []
                                current_actions = []

                            # Add user message (extract original user input from structured content)
                            content = extract_user_input(message_json.get("content", ""))
                            # A mid-turn compaction leaves a synthetic "resume"
                            # instruction as a user message so the model keeps
                            # working. It is not something the user typed — skip
                            # it so the transcript shows no phantom user bubble.
                            if is_compact_resume_text(content):
                                continue
                            user_msg: Dict[str, Any] = {
                                "role": "user",
                                "source_id": row_id,
                                "content": content,
                                "timestamp": created_at_iso,
                                "created_at": created_at_iso,
                            }
                            # Attach the turn's resolved @-context (if any) so the
                            # front-end can re-render referenced tables/metrics/etc.
                            turn_no = turn_map.get(row_id)
                            if turn_no is not None and turn_no in context_map:
                                user_msg["at_context"] = context_map[turn_no]
                            if row_id in content_map:
                                user_msg["message_contents"] = content_map[row_id]
                            messages.append(user_msg)
                            continue

                        # Handle function calls (tool calls)
                        if msg_type == "function_call":
                            tool_name = message_json.get("name", "unknown")
                            arguments = message_json.get("arguments", "{}")

                            # Initialize assistant group if needed
                            if not current_assistant_group:
                                current_assistant_group = {
                                    "role": "assistant",
                                    "source_id": row_id,
                                    "content": "",
                                    "timestamp": created_at_iso,
                                    "created_at": created_at_iso,
                                }

                            # Parse arguments
                            try:
                                args_dict = json.loads(arguments) if arguments else {}
                                args_str = str(args_dict)[:60]
                                assistant_progress.append(f"✓ Tool call: {tool_name}({args_str})")
                            except (json.JSONDecodeError, ValueError, TypeError):
                                args_dict = {}
                                assistant_progress.append(f"✓ Tool call: {tool_name}")

                            # Create ActionHistory for tool call (use original call_id from SDK)
                            action = ActionHistory(
                                action_id=message_json.get("call_id", f"history_{row_id}"),
                                role=ActionRole.TOOL,
                                messages=f"Tool call: {tool_name}",
                                action_type=tool_name,
                                input={"function_name": tool_name, "arguments": arguments},
                                output=None,  # Will be filled by next function_call_output
                                status=ActionStatus.PROCESSING,
                                start_time=datetime.fromisoformat(created_at) if created_at else datetime.now(),
                            )
                            current_actions.append(action)
                            continue

                        # Handle function outputs (tool results)
                        if msg_type == "function_call_output":
                            # Create a new SUCCESS action for the tool output
                            if current_actions:
                                # Pair with the matching PROCESSING call by call_id so that
                                # interleaved tool calls (multiple function_call messages
                                # before any output) are matched correctly on resume.
                                output_call_id = message_json.get("call_id")
                                last_action = None
                                if output_call_id:
                                    for candidate in reversed(current_actions):
                                        if (
                                            candidate.action_id == output_call_id
                                            and candidate.status == ActionStatus.PROCESSING
                                        ):
                                            last_action = candidate
                                            break
                                if last_action is None:
                                    last_action = current_actions[-1]

                                # Extract output directly from message_json
                                from datus.utils.image_content import image_result_for_display

                                output_text = image_result_for_display(message_json.get("output", ""))

                                # Try to parse as Python literal (the output is stored as string repr of dict)
                                output_data = {}
                                if isinstance(output_text, dict):
                                    output_data = output_text
                                elif output_text:
                                    if not isinstance(output_text, str):
                                        output_text = json.dumps(output_text, ensure_ascii=False)
                                    try:
                                        # Try ast.literal_eval first (safer than eval)
                                        output_data = ast.literal_eval(output_text)
                                    except (ValueError, SyntaxError):
                                        # If that fails, try json.loads
                                        try:
                                            output_data = json.loads(output_text)
                                        except json.JSONDecodeError:
                                            # Last resort: store as string
                                            output_data = {"result": output_text}

                                # Create a new SUCCESS action, prefix with "complete_" like openai_compatible.py
                                call_id = message_json.get("call_id", last_action.action_id)
                                success_action = ActionHistory(
                                    action_id="complete_" + call_id,
                                    role=ActionRole.TOOL,
                                    messages=f"Tool result: {last_action.action_type}",
                                    action_type=last_action.action_type,
                                    input=last_action.input,
                                    output=output_data,
                                    status=ActionStatus.SUCCESS,
                                    start_time=last_action.start_time,
                                    end_time=datetime.fromisoformat(created_at) if created_at else datetime.now(),
                                )
                                success_action._indexed_child_session_id = indexed_children.get((row_id, call_id))
                                current_actions.append(success_action)
                            continue

                        # Handle assistant messages (thinking and final output)
                        if role == "assistant":
                            # Assistant message - aggregate consecutive ones
                            content_array = message_json.get("content", [])
                            if isinstance(content_array, str) and any(
                                part.get("type") == "node-response" and part.get("payload", {}).get("deferred")
                                for part in content_map.get(row_id, [])
                            ):
                                content_array = [{"type": "text", "text": content_array}]
                            had_prior_assistant_text = any(
                                action.role == ActionRole.ASSISTANT for action in current_actions
                            )
                            assistant_message_text = "\n".join(
                                str(item.get("text", ""))
                                for item in content_array
                                if isinstance(item, dict)
                                and item.get("type") in ("output_text", "text")
                                and item.get("text")
                                and not (
                                    had_prior_assistant_text
                                    and str(item.get("text", "")).startswith("[Agent stopped after reaching max_turns=")
                                )
                            )
                            assistant_text_recorded = False

                            for item in content_array:
                                if not isinstance(item, dict):
                                    continue

                                item_type = item.get("type", "")
                                text = item.get("text", "")

                                # Accept both OpenAI-style ``output_text`` and
                                # Anthropic-style ``text`` blocks. ClaudeModel's
                                # native OAuth path persists assistant turns as
                                # ``[{"type": "text", "text": ...}]`` (Anthropic's
                                # wire format, needed so ``session.get_items()``
                                # replays back into the API verbatim). Without
                                # ``"text"`` here, Claude assistant turns are
                                # silently skipped on resume — no group gets
                                # initialised, no content lands in ``messages``,
                                # and the user sees only their own input.
                                if item_type in ("output_text", "text") and text:
                                    # Initialize assistant group if needed
                                    if not current_assistant_group:
                                        current_assistant_group = {
                                            "role": "assistant",
                                            "source_id": row_id,
                                            "content": "",
                                            "timestamp": created_at_iso,
                                            "created_at": created_at_iso,
                                        }

                                    # This is an internal replay-safety marker,
                                    # not model output. If the exhausted final
                                    # turn also emitted text before tool_use, do
                                    # not let the marker become the last assistant
                                    # action and overwrite that real text on resume.
                                    if not assistant_message_text or assistant_text_recorded:
                                        continue
                                    assistant_text_recorded = True

                                    # Add to progress
                                    assistant_progress.append(f"💭Thinking: {assistant_message_text}")

                                    # Create ActionHistory for thinking (use response_id from provider)
                                    response_id = message_json.get("provider_data", {}).get(
                                        "response_id", message_json.get("id", f"history_{row_id}")
                                    )
                                    thinking_action = ActionHistory(
                                        action_id=response_id,
                                        role=ActionRole.ASSISTANT,
                                        messages=assistant_message_text,
                                        action_type="thinking",
                                        input={"_response_text_blocks": assistant_text_blocks(content_array)},
                                        output={"raw_output": assistant_message_text},
                                        status=ActionStatus.SUCCESS,
                                        start_time=(
                                            datetime.fromisoformat(created_at) if created_at else datetime.now()
                                        ),
                                        end_time=(datetime.fromisoformat(created_at) if created_at else datetime.now()),
                                    )
                                    for part in content_map.get(row_id, []):
                                        if part.get("type") == "node-response":
                                            saved = part.get("payload", {})
                                            thinking_action.input = {
                                                **thinking_action.input,
                                                "_node_class": saved.get("node_class"),
                                                "_response_content": saved.get("content"),
                                                "_defer_model_output": saved.get("deferred", False),
                                            }
                                    current_actions.append(thinking_action)

                                # Native tool calls live inside the assistant
                                # content as tool_use / server_tool_use blocks.
                                if item_type in ("tool_use", "server_tool_use"):
                                    if not current_assistant_group:
                                        current_assistant_group = {
                                            "role": "assistant",
                                            "source_id": row_id,
                                            "content": "",
                                            "timestamp": created_at_iso,
                                            "created_at": created_at_iso,
                                        }
                                    self._restore_native_tool_call(
                                        item, current_actions, assistant_progress, created_at
                                    )

                                # Server-side web tools return their result inline
                                # in the same assistant message (not as a user
                                # tool_result), keyed by tool_use_id.
                                if item_type in ("web_search_tool_result", "web_fetch_tool_result"):
                                    self._attach_native_tool_result(
                                        current_actions,
                                        item.get("tool_use_id"),
                                        item.get("content"),
                                        created_at,
                                    )

                    except (json.JSONDecodeError, TypeError) as e:
                        logger.debug(f"Skipping malformed message: {e}")
                        continue

                # Flush any remaining assistant group
                if current_assistant_group:
                    final_action = self._parse_final_output(current_actions, current_assistant_group)
                    if final_action:
                        current_actions.append(final_action)

                    if not current_assistant_group.get("content"):
                        current_assistant_group["content"] = "Processing completed"
                    if assistant_progress:
                        current_assistant_group["progress_messages"] = assistant_progress
                    if current_actions:
                        current_assistant_group["actions"] = current_actions.copy()
                    messages.append(current_assistant_group)

        except HistoryArchiveReadError:
            raise
        except Exception as e:
            logger.exception(f"Failed to load session messages for {session_id}: {e}")

        return messages

    def _restore_native_tool_call(
        self,
        item: Dict[str, Any],
        current_actions: List[ActionHistory],
        assistant_progress: List[str],
        created_at: Optional[str],
    ) -> None:
        """Build a PROCESSING tool action from a Claude-native content block.

        ``ClaudeModel``'s OAuth path persists tool calls as ``tool_use`` /
        ``server_tool_use`` blocks INSIDE the assistant message content (not as
        flat ``function_call`` messages). Without restoring them here, the
        resumed TUI shows assistant text but drops every tool-call card. Mirrors
        the ``function_call`` branch's ActionHistory shape so the renderer treats
        native and OpenAI sessions identically.
        """
        tool_name = item.get("name", "unknown")
        tool_input = item.get("input", {})
        try:
            arguments = json.dumps(tool_input, ensure_ascii=False) if not isinstance(tool_input, str) else tool_input
        except (TypeError, ValueError):
            arguments = "{}"
        assistant_progress.append(f"✓ Tool call: {tool_name}({arguments[:60]})")
        action = ActionHistory(
            action_id=item.get("id", str(uuid.uuid4())),
            role=ActionRole.TOOL,
            messages=f"Tool call: {tool_name}",
            action_type=tool_name,
            input={"function_name": tool_name, "arguments": arguments},
            output=None,
            status=ActionStatus.PROCESSING,
            start_time=datetime.fromisoformat(created_at) if created_at else datetime.now(),
        )
        current_actions.append(action)

    def _attach_native_tool_result(
        self,
        current_actions: List[ActionHistory],
        tool_use_id: Optional[str],
        raw_content: Any,
        created_at: Optional[str],
        *,
        indexed_child_session_id: Optional[str] = None,
    ) -> None:
        """Pair a Claude-native tool result with its in-flight tool_use action.

        Mirrors the ``function_call_output`` path but for Anthropic blocks
        (``tool_result`` in a user message, or ``web_search_tool_result`` /
        ``web_fetch_tool_result`` inline in an assistant message), so the resumed
        transcript renders the tool's output card instead of dropping it.
        """
        if not current_actions:
            return
        if isinstance(raw_content, list):
            output_text = " ".join(p.get("text", "") for p in raw_content if isinstance(p, dict)).strip()
        elif isinstance(raw_content, str):
            output_text = raw_content
        else:
            output_text = json.dumps(raw_content, ensure_ascii=False) if raw_content is not None else ""

        # Match by tool_use_id; fall back to the most recent in-flight tool call
        # only when no id is available (mirrors function_call_output).
        match = None
        if tool_use_id:
            for cand in reversed(current_actions):
                if cand.action_id == tool_use_id and cand.status == ActionStatus.PROCESSING:
                    match = cand
                    break
        else:
            for cand in reversed(current_actions):
                if cand.status == ActionStatus.PROCESSING and cand.role == ActionRole.TOOL:
                    match = cand
                    break
        if match is None:
            return

        output_data = {}
        if output_text:
            try:
                output_data = ast.literal_eval(output_text)
            except (ValueError, SyntaxError):
                try:
                    output_data = json.loads(output_text)
                except json.JSONDecodeError:
                    output_data = {"result": output_text}

        success_action = ActionHistory(
            action_id="complete_" + (tool_use_id or match.action_id),
            role=ActionRole.TOOL,
            messages=f"Tool result: {match.action_type}",
            action_type=match.action_type,
            input=match.input,
            output=output_data,
            status=ActionStatus.SUCCESS,
            start_time=match.start_time,
            end_time=datetime.fromisoformat(created_at) if created_at else datetime.now(),
        )
        success_action._indexed_child_session_id = indexed_child_session_id
        current_actions.append(success_action)

    @staticmethod
    def _close_sdk_session(session: Any) -> None:
        """Close the SQLite connections a cached SDK session holds.

        For a file database the SDK opens one connection per worker thread that
        touches the session and keeps every one of them until ``close()``.
        Dropping the object does not release them while anything still
        references it, so each discarded session must be closed explicitly.
        """
        close = getattr(session, "close", None)
        if not callable(close):
            return
        try:
            close()
        except Exception:
            logger.warning("Failed to close session %s", getattr(session, "session_id", None), exc_info=True)

    def _release_cached_sessions(self) -> list:
        released = []
        for session_id in list(self._sessions.keys()):
            released.append(self._sessions.pop(session_id))
            logger.debug(f"Closed session: {session_id}")
        return released

    def close_all_sessions(self) -> None:
        """Close all cached sessions and release their SQLite connections.

        Waits on each session's SQLite lock; async callers use ``aclose_all_sessions``.
        """
        for session in self._release_cached_sessions():
            self._close_sdk_session(session)

    async def aclose_all_sessions(self) -> None:
        """Close all cached sessions, waiting for their SQLite locks in a worker thread.

        The cache is emptied on the caller's thread first, so the worker never
        touches ``_sessions``.
        """
        released = self._release_cached_sessions()
        if not released:
            return

        def close_released() -> None:
            for session in released:
                self._close_sdk_session(session)

        await close_in_worker_thread(close_released)
