# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Materialize a standalone, idle conversation, including pre-compaction history."""

import json
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from datus.models.history_archive import HISTORY_REWRITE_KEY, HISTORY_VERSION_KEY, HistoryArchive, _tool_events
from datus.models.session_manager import SESSION_DISPLAY_NAME_KEY, SessionManager, _open_sqlite
from datus.models.sqlite_session import SESSION_META_TABLE, SESSION_TITLE_KEY
from datus.schemas.database_context import EXECUTION_CONTEXT_META_KEY


class SessionNotReady(ValueError):
    """No complete, stable turn is available for copying."""


def _check_tail(db: sqlite3.Connection, sid: str) -> None:
    pending = set()
    last = {}
    for (raw,) in db.execute("SELECT message_data FROM agent_messages WHERE session_id=? ORDER BY id", (sid,)):
        last = json.loads(raw)
        for call, name, _ in _tool_events(last):
            if name is None:
                pending.discard(call)
            else:
                pending.add(call)
    if pending or last.get("role") != "assistant":
        raise SessionNotReady("Conversation has no completed reply")


def _copy_data(source: Path, dest: Path, old: str, new: str) -> None:
    # Never follow a link out of the user's session tree. Keep content-addressed
    # tool output bytes intact; only compact dumps contain managed references.
    if source.is_symlink():
        raise ValueError("Unsafe session data")
    if not source.exists():
        return
    dest.mkdir(parents=True)
    for path in source.iterdir():
        target = dest / path.name
        if path.is_symlink():
            raise ValueError("Unsafe session data")
        if path.is_dir():
            _copy_data(path, target, old, new)
        elif path.is_file():
            if path.suffix == ".jsonl":
                with path.open("rb") as reader, target.open("xb") as writer:
                    for line in reader:
                        writer.write(line.replace(old.encode(), new.encode()))
            else:
                shutil.copyfile(path, target)


def _copy_database(source: Path, target: Path, old: str, new: str, title: str | None) -> None:
    sid, tid = source.stem, target.stem
    src_dir, dst_dir = source.with_suffix(""), target.with_suffix("")
    if sid in (".", "..") or source.is_symlink() or src_dir.is_symlink():
        raise ValueError("Unsafe session path")
    before = source.stat()
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:  # noqa: TID251
        version = src.execute("PRAGMA data_version").fetchone()
        with _open_sqlite(target) as db:
            src.backup(db)
            db.execute("PRAGMA journal_mode=DELETE")
            db.execute("BEGIN")
            db.execute("PRAGMA defer_foreign_keys=ON")
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not db.execute("SELECT 1 FROM agent_sessions WHERE session_id=?", (sid,)).fetchone():
                raise FileNotFoundError("Session not found")
            if title is not None:
                _check_tail(db, sid)
            if not db.execute("SELECT 1 FROM message_structure WHERE session_id=?", (sid,)).fetchone():
                raise SessionNotReady("No replayable messages")
            if "running_turn_usage" in tables and db.execute("SELECT 1 FROM running_turn_usage").fetchone():
                raise SessionNotReady("Turn still in progress")

            # Keep message IDs, branch positions and call IDs local to the new
            # database. Usage and runtime decisions belong to the original run.
            if "turn_usage" in tables:
                db.execute("DELETE FROM turn_usage")
            db.execute(SESSION_META_TABLE)
            db.execute(
                "DELETE FROM session_meta WHERE key NOT IN (?,?,?,?) AND key NOT GLOB 'execution_context.turn.*'",
                (SESSION_TITLE_KEY, HISTORY_VERSION_KEY, HISTORY_REWRITE_KEY, EXECUTION_CONTEXT_META_KEY),
            )
            for table in (
                "agent_sessions",
                "agent_messages",
                "message_structure",
                "session_meta",
                "user_message_context",
                "chat_message_contents",
            ):
                if table in tables:
                    db.execute(f"UPDATE {table} SET session_id=? WHERE session_id=?", (tid, sid))
            db.execute("UPDATE agent_sessions SET created_at=CURRENT_TIMESTAMP,updated_at=CURRENT_TIMESTAMP")
            if title is not None:
                SessionManager._upsert_meta(db, tid, SESSION_DISPLAY_NAME_KEY, title)
            for table, column in (
                ("agent_messages", "message_data"),
                ("chat_message_contents", "contents_json"),
                ("user_message_context", "context_json"),
            ):
                if table in tables:
                    db.execute(
                        f"UPDATE {table} SET {column}=replace({column},?,?) WHERE instr({column},?)", (old, new, old)
                    )

            # Rebuild offsets, hashes and prompt anchors when absolute archive
            # paths change length. Read each segment through its checksum guard.
            archive = HistoryArchive(src, source, sid)
            if archive.hidden_through:
                for table in ("chat_history_records", "chat_history_segments", "chat_history_tasks"):
                    if table in tables:
                        db.execute(f"DELETE FROM {table}")
                dest = HistoryArchive(db, target, tid)
                for _, first, last, _, _ in archive._segments(1, archive.hidden_through):
                    rows = [
                        (idx, raw.replace(old, new), stamp, turn)
                        for idx, raw, stamp, turn in archive.archived_rows(first, last)
                    ]
                    if not rows or rows[0][0] != first or rows[-1][0] != last:
                        raise SessionNotReady("Missing archive records")
                    dest.write_segment(rows, archive.hidden_through)
                # Task markers can reference files that are not published yet.
                if "chat_history_tasks" in tables:
                    db.execute("DELETE FROM chat_history_tasks")
                    db.executemany(
                        "INSERT INTO chat_history_tasks VALUES (?,?,?,?)",
                        src.execute(
                            "SELECT ?,message_id,call_id,child_id FROM chat_history_tasks WHERE session_id=?",
                            (tid, sid),
                        ),
                    )
            if db.execute("PRAGMA foreign_key_check").fetchone():
                raise SessionNotReady("Broken message references")

        _copy_data(src_dir / "data", dst_dir / "data", old, new)
        # Child IDs are local to the parent directory, including nested tasks.
        for child in src_dir.glob("*.db"):
            dst_dir.mkdir(exist_ok=True)
            _copy_database(child, dst_dir / child.name, old, new, None)
        if not os.path.samestat(before, source.stat()) or version != src.execute("PRAGMA data_version").fetchone():
            raise SessionNotReady("Conversation changed during copy")


def fork_session(manager: SessionManager, source_id: str, target_id: str, display_name: str) -> None:
    """Publish a snapshot under a host-allocated ID, never overwrite an existing session."""
    for sid in (source_id, target_id):
        manager._validate_session_id(sid)
        if sid in (".", "..") or sid.endswith(".db"):
            raise ValueError("Invalid session ID")
    root = Path(manager.session_dir).resolve()
    source = root / f"{source_id}.db"
    target = root / f"{target_id}.db"
    resources = root / target_id
    if target.exists() or resources.exists() or resources.is_symlink():
        raise FileExistsError("Session already exists")

    with TemporaryDirectory(dir=root, prefix=".fork-") as tmp:
        staged = Path(tmp) / target.name
        _copy_database(source, staged, f"{root}/{source_id}/", f"{resources}/", display_name)
        assets = staged.with_suffix("")
        has_assets = assets.exists()
        if has_assets:
            try:
                assets.rename(resources)
            except OSError as exc:
                if resources.exists():
                    raise FileExistsError("Session already exists") from exc
                raise
        try:
            # The directory listing discovers *.db only. Publish the closed,
            # self-contained SQLite file last, with exclusive create semantics.
            os.link(staged, target)
        except BaseException:
            if has_assets and not target.exists():
                shutil.rmtree(resources)
            raise
