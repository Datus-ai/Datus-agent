# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Materialize a standalone, idle conversation, including pre-compaction history."""

import json
import os
import re
import shutil
import sqlite3
import stat
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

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


def _relocate_arguments(raw_args: str, path: Callable[[str], str]) -> str:
    """Decode only a tool call's arguments, leaving free text and other JSON untouched."""
    try:
        args = json.loads(raw_args)
    except json.JSONDecodeError:
        return raw_args
    if not isinstance(args, dict):
        return raw_args

    def update(value: Any, key: str = "") -> Any:
        if isinstance(value, dict):
            return {name: update(item, name) for name, item in value.items()}
        if isinstance(value, list):
            return [update(item, key) for item in value]
        if isinstance(value, str) and key in {"path", "paths", "file_path", "archive_path"}:
            return path(value)
        return value

    updated = update(args)
    return raw_args if updated == args else json.dumps(updated, ensure_ascii=False)


def _relocate(raw: str, roots: tuple[Path, ...], destination: Path) -> str:
    """Decode the JSON envelope before matching paths, including escaped Unicode."""

    def path(value: str) -> str:
        if "data" not in value or "\x00" in value:
            return value

        candidate = Path(value)
        for root in roots:
            if not candidate.is_relative_to(root):
                continue

            relative = candidate.relative_to(root)
            if ".." in relative.parts:
                return value

            # Only data/ trees and actual child databases are copied. Never
            # resolve a path supplied by a message outside this namespace.
            if "data" not in relative.parts:
                return value
            parent = root
            for part in relative.parts:
                if part == "data":
                    return str(destination / relative) + ("/" if value.endswith("/") else "")
                if not (parent / f"{part}.db").is_file():
                    return value
                parent /= part
        return value

    def quoted(match: re.Match[str]) -> str:
        try:
            value = json.loads(match[2])
        except json.JSONDecodeError:
            return match[0]
        updated = path(value)
        return match[1] + json.dumps(updated, ensure_ascii=False) if updated != value else match[0]

    def visit(value: Any) -> Any:
        if isinstance(value, list):
            return [visit(item) for item in value]
        if isinstance(value, dict):
            # A user's question can quote a path, even a whole recovery marker.
            if value.get("type") in ("input_text", "markdown"):
                return value
            if value.get("role") == "user":
                content = value.get("content")
                if not isinstance(content, list):
                    return value
                # Anthropic represents tool outputs as user-role blocks.
                return {
                    **value,
                    "content": [
                        visit(block) if isinstance(block, dict) and block.get("type") == "tool_result" else block
                        for block in content
                    ],
                }
            if value.get("type") == "function_call" and isinstance(value.get("arguments"), str):
                return {**value, "arguments": _relocate_arguments(value["arguments"], path)}
            return {key: visit(item) for key, item in value.items()}
        if not isinstance(value, str):
            return value

        # Compact summaries contain JSON string literals inside the outer message.
        text = re.sub(r'(Full session history \(JSONL\): |"archive_path"\s*:\s*)("(?:[^"\\]|\\.)*")', quoted, value)
        text = re.sub(r"(\[DATUS_ARCHIVED\] path=)([^\r\n]*?)(?= preview=)", lambda m: m[1] + path(m[2]), text)
        return path(text)

    if not raw.strip():
        return raw

    item = json.loads(raw)
    updated = visit(item)
    return raw if updated == item else json.dumps(updated, ensure_ascii=False)


def _copy_data(source: Path, dest: Path, roots: tuple[Path, ...], destination: Path) -> None:
    # Never follow a link out of the user's session tree. Keep content-addressed
    # tool output bytes intact; only compact dumps contain managed references.
    if source.is_symlink():
        raise ValueError("Unsafe session data")
    if not source.exists():
        return
    dest.mkdir(mode=0o700, parents=True)
    for path in source.iterdir():
        target = dest / path.name
        if path.is_symlink():
            raise ValueError("Unsafe session data")
        if path.is_dir():
            _copy_data(path, target, roots, destination)
        elif path.is_file():
            # Apply the source's owner bits at creation, before the first byte
            # is written. Never grant group/other access, even with umask 022.
            mode = path.stat().st_mode & 0o600
            with (
                path.open("rb") as reader,
                open(target, "xb", opener=lambda name, flags, mode=mode: os.open(name, flags, mode)) as writer,
            ):
                if path.match("history_*.jsonl"):
                    for line in reader:
                        raw = line.decode("utf-8").rstrip("\r\n")
                        writer.write((_relocate(raw, roots, destination) + "\n").encode())
                else:
                    shutil.copyfileobj(reader, writer)


def _copy_database(source: Path, target: Path, roots: tuple[Path, ...], destination: Path, title: str | None) -> None:
    sid, tid = source.stem, target.stem
    src_dir, dst_dir = source.with_suffix(""), target.with_suffix("")
    if sid in (".", "..") or source.is_symlink() or src_dir.is_symlink():
        raise ValueError("Unsafe session path")
    before = source.stat()
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:  # noqa: TID251
        version = src.execute("PRAGMA data_version").fetchone()
        # SQLite otherwise creates a group/world-readable file under umask 022.
        target.touch(mode=before.st_mode & 0o600, exist_ok=False)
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
            db.create_function("relocate", 1, lambda raw: _relocate(raw, roots, destination))
            for table, column in (
                ("agent_messages", "message_data"),
                ("chat_message_contents", "contents_json"),
                ("user_message_context", "context_json"),
            ):
                if table in tables:
                    db.execute(f"UPDATE {table} SET {column}=relocate({column}) WHERE {column} IS NOT NULL")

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
                        (idx, _relocate(raw, roots, destination), stamp, turn)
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

        _copy_data(src_dir / "data", dst_dir / "data", roots, destination)
        # Child IDs are local to the parent directory, including nested tasks.
        for child in src_dir.glob("*.db"):
            dst_dir.mkdir(exist_ok=True)
            _copy_database(child, dst_dir / child.name, roots, destination, None)
        if not os.path.samestat(before, source.stat()) or version != src.execute("PRAGMA data_version").fetchone():
            raise SessionNotReady("Conversation changed during copy")


def _publish_assets(assets: Path, resources: Path, owned: dict[Path, os.stat_result]) -> None:
    """Claim every directory and file exclusively, including the resource root."""

    def publish(relative: Path) -> None:
        source = assets / relative
        target = resources / relative
        info = source.lstat()
        if stat.S_ISDIR(info.st_mode):
            # POSIX rename can replace an existing empty directory.
            target.mkdir(mode=0o700)
            owned[relative] = target.lstat()
            for child in source.iterdir():
                publish(relative / child.name)
        else:
            os.link(source, target)
            owned[relative] = info

    publish(Path("."))


def _rollback_assets(root: Path, owned: dict[Path, os.stat_result]) -> None:
    """Remove only the entries we staged, leaving competing files and directories intact."""

    def remove(relative: Path) -> None:
        original = owned.get(relative)
        if original is None:
            return
        entry = root / relative
        try:
            current = entry.lstat()
            if not os.path.samestat(original, current):
                return
            if stat.S_ISDIR(current.st_mode):
                for child in entry.iterdir():
                    remove(relative / child.name)
                if not any(entry.iterdir()):
                    entry.rmdir()
            elif (original.st_size, original.st_mtime_ns) == (current.st_size, current.st_mtime_ns):
                entry.unlink()
        except FileNotFoundError:
            return

    remove(Path("."))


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
        # Tools can persist the configured spelling while SQLite uses the resolved root.
        roots = (Path(manager.session_dir) / source_id, root / source_id)
        _copy_database(source, staged, roots, resources, display_name)
        # Even a text-only fork must not adopt another writer's resource tree.
        assets = staged.with_suffix("")
        assets.mkdir(mode=0o700, exist_ok=True)
        owned = {}
        try:
            _publish_assets(assets, resources, owned)

            # The directory listing discovers *.db only. Publish the closed,
            # self-contained SQLite file last, with exclusive create semantics.
            os.link(staged, target)
        except BaseException:
            if owned and (not target.exists() or not target.samefile(staged)):
                _rollback_assets(resources, owned)
            raise
