# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Materialize a standalone, idle conversation, including pre-compaction history."""

import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import uuid
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from datus.models.history_archive import (
    HISTORY_REWRITE_KEY,
    HISTORY_VERSION_KEY,
    HistoryArchive,
    _archived_task_output,
    _starts_implicit_run,
    _tool_events,
    task_child_session_id,
    user_prompt,
)
from datus.models.session_manager import SESSION_DISPLAY_NAME_KEY, SessionManager, _open_sqlite
from datus.models.sqlite_session import SESSION_META_TABLE, SESSION_TITLE_KEY, DatusSQLiteSession
from datus.schemas.database_context import EXECUTION_CONTEXT_META_KEY
from datus.utils.image_content import replace_images
from datus.utils.result_pagination import SnapshotStore
from datus.utils.tool_archive import is_archived_output
from datus.utils.tool_result_store import _RESULT_ID, parse_result


class SessionNotReady(ValueError):
    """No complete, stable turn is available for copying."""


@dataclass(frozen=True)
class ForkPoint:
    """One-based history prompt and its stable ID. Editing excludes the prompt itself."""

    turn_index: int
    message_id: str
    before: bool = False


def _retain_tool_result(
    output: Any, data_dir: Path, retained: set[Path], *, task_runs: dict[str, list[bool]] | None = None
) -> None:
    """Resolve continuation IDs only from tool results inside the retained prefix."""
    parsed = parse_result(output)
    if isinstance(parsed, list):
        if task_runs is None:
            for block in parsed:
                if isinstance(block, dict) and block.get("type") in ("text", "input_text", "output_text"):
                    _retain_tool_result(block.get("text"), data_dir, retained)
            return
        parsed = parse_result("\n".join(str(b.get("text", "")) for b in parsed if isinstance(b, dict)))

    body = parse_result(parsed.get("result", parsed)) if isinstance(parsed, dict) else parsed
    if is_archived_output(body):
        # Check the session directory and digest before reading a marker. Never follow nested markers.
        archived = _archived_task_output(body, data_dir)
        if archived is None and task_runs is not None:
            raise SessionNotReady("Task history unavailable")
        parsed = parse_result(archived)
        body = parse_result(parsed.get("result", parsed)) if isinstance(parsed, dict) else parsed
    if not isinstance(body, dict):
        return

    # gen_table rejects an unverified resume before starting the child stream.
    if task_runs is not None and body.get("blocker_code") != "table_target_unverified":
        child = task_child_session_id({"result": body}, archive_dir=data_dir)
        if child:
            task_runs.setdefault(child, []).append(bool(parsed.get("success", True)))

    extra = body.get("extra")
    if not isinstance(extra, dict):
        return

    snapshot_id = extra.get("snapshot_id")
    if isinstance(snapshot_id, str):
        retained.add(SnapshotStore.path_for(data_dir, snapshot_id))

    rid = extra.get("result_id")
    if extra.get("read_with") == "read_tool_result" and isinstance(rid, str) and _RESULT_ID.fullmatch(rid):
        retained.update(data_dir / "tool_results" / f"{rid}.{suffix}" for suffix in ("json", "raw"))


def _restore_prefix(
    archive: HistoryArchive,
    db: sqlite3.Connection,
    tables: set[str],
    point: ForkPoint | list[bool],
    retained: set[Path],
) -> dict[str, list[bool]]:
    """Replay original rows only. A compact summary can span both sides of the cut.

    A child can be reused across task calls. Keep only the runs referenced by
    the retained parent results, including a possible initial promptless run.
    """
    sid = archive.session_id
    data_dir = archive.directory.parent / "data"
    anchor = point if isinstance(point, ForkPoint) else None
    completed = point if isinstance(point, list) else []
    count = anchor.turn_index - int(anchor.before) if anchor else len(completed)
    if count < 0 or (anchor and anchor.turn_index < 1):
        raise SessionNotReady("Invalid turn")

    db.execute("DELETE FROM message_structure")
    db.execute("DELETE FROM agent_messages")
    for table in ("chat_history_records", "chat_history_segments", "chat_history_tasks"):
        if table in tables:
            db.execute(f"DELETE FROM {table}")
    db.execute("DELETE FROM session_meta WHERE key IN (?,?)", (HISTORY_REWRITE_KEY, EXECUTION_CONTEXT_META_KEY))

    children: dict[str, list[bool]] = {}
    replied = False
    calls = {}
    current = last_turn = 0
    matched = False
    with closing(DatusSQLiteSession(session_id=sid)) as classifier:
        for seq, (row_id, raw, stamp, turn) in enumerate(archive.rows(1, archive.snapshot()), 1):
            item = json.loads(raw)
            if user_prompt(item) is not None:
                # Queued input can add user rows before a child answers. Failed
                # runs may have no final assistant row before the next resume.
                if anchor or not current or replied or not completed[current - 1]:
                    current += 1
                if anchor and current == anchor.turn_index:
                    matched = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{sid}:{row_id}")) == anchor.message_id
                if current > count:
                    break
            elif not anchor and not current and _starts_implicit_run(item):
                current = 1

            if not count:
                continue

            for call, name, output in _tool_events(item):
                if name is not None:
                    calls[call] = name
                    continue

                task_runs = children if calls.pop(call, None) == "task" else None
                _retain_tool_result(output, data_dir, retained, task_runs=task_runs)

            replied = item.get("role") == "assistant" and not calls
            last_turn = turn if turn is not None else current
            db.execute(
                "INSERT INTO agent_messages(id,session_id,message_data,created_at) VALUES(?,?,?,?)",
                (row_id, sid, raw, stamp),
            )
            db.execute(
                "INSERT INTO message_structure(session_id,message_id,message_type,sequence_number,"
                "user_turn_number,branch_turn_number,tool_name,created_at) VALUES(?,?,?,?,?,?,?,?)",
                (
                    sid,
                    row_id,
                    classifier._classify_message_type(item),
                    seq,
                    last_turn,
                    last_turn,
                    classifier._extract_tool_name(item),
                    stamp,
                ),
            )

    if (anchor and not matched) or current < count or calls:
        raise SessionNotReady("Turn is unavailable or incomplete")
    if not count:
        db.execute("DELETE FROM session_meta WHERE key=?", (SESSION_TITLE_KEY,))
    if "chat_message_contents" in tables:
        db.execute("DELETE FROM chat_message_contents WHERE message_id NOT IN (SELECT id FROM agent_messages)")
    if "user_message_context" in tables:
        db.execute("DELETE FROM user_message_context WHERE user_turn_number>?", (last_turn,))

    # An unversioned current database selection can belong to a later turn.
    db.execute(
        "DELETE FROM session_meta WHERE key GLOB 'execution_context.turn.*' "
        "AND CAST(substr(key,length('execution_context.turn.')+1) AS INTEGER)>?",
        (last_turn,),
    )
    db.execute(
        "INSERT INTO session_meta SELECT session_id,?,value FROM session_meta "
        "WHERE key GLOB 'execution_context.turn.*' "
        "ORDER BY CAST(substr(key,length('execution_context.turn.')+1) AS INTEGER) DESC LIMIT 1",
        (EXECUTION_CONTEXT_META_KEY,),
    )
    return children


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


def _relocate(raw: str, roots: tuple[Path, ...], destination: Path, retained: set[Path] | None = None) -> str:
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
                    if retained is not None:
                        retained.add(roots[-1] / relative)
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


def _dump_digest(item: Any) -> bytes:
    return hashlib.sha256(json.dumps(item, sort_keys=True).encode()).digest()


def _copy_data(
    source: Path,
    dest: Path,
    roots: tuple[Path, ...],
    destination: Path,
    retained: set[Path] | None = None,
    dump_rows: set[bytes] | None = None,
) -> None:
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
            _copy_data(path, target, roots, destination, retained, dump_rows)
        elif path.is_file():
            if retained is not None and path not in retained:
                continue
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
                        relocated = _relocate(raw, roots, destination)
                        if dump_rows is None or _dump_digest(json.loads(relocated)) in dump_rows:
                            writer.write((relocated + "\n").encode())
                else:
                    shutil.copyfileobj(reader, writer)


def _copy_database(
    source: Path,
    target: Path,
    roots: tuple[Path, ...],
    destination: Path,
    title: str | None,
    point: ForkPoint | list[bool] | None = None,
) -> None:
    sid, tid = source.stem, target.stem
    src_dir, dst_dir = source.with_suffix(""), target.with_suffix("")
    if sid in (".", "..") or source.is_symlink() or src_dir.is_symlink():
        raise ValueError("Unsafe session path")
    retained = None
    children = None
    before = source.stat()
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:  # noqa: TID251
        version = src.execute("PRAGMA data_version").fetchone()
        # The independent copy must be private and writable even for a read-only source.
        target.touch(mode=0o600, exist_ok=False)
        with _open_sqlite(target) as db:
            src.backup(db)
            db.execute("PRAGMA journal_mode=DELETE")
            if point is not None:
                # The backup contains the suffix until replay replaces it.
                db.execute("PRAGMA secure_delete=ON")
            db.execute("BEGIN")
            db.execute("PRAGMA defer_foreign_keys=ON")
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not db.execute("SELECT 1 FROM agent_sessions WHERE session_id=?", (sid,)).fetchone():
                raise FileNotFoundError("Session not found")
            if "running_turn_usage" in tables and db.execute("SELECT 1 FROM running_turn_usage").fetchone():
                raise SessionNotReady("Turn still in progress")

            # Keep message IDs, branch positions and call IDs local to the new
            # database. Usage and runtime decisions belong to the original run.
            if "turn_usage" in tables:
                db.execute("DELETE FROM turn_usage")
            db.execute(SESSION_META_TABLE)
            archive = HistoryArchive(src, source, sid)
            if point is not None:
                retained = set()
                children = _restore_prefix(archive, db, tables, point, retained)
            empty = isinstance(point, ForkPoint) and point.before and point.turn_index == 1
            if title is not None and not empty:
                _check_tail(db, sid)
            if not empty and not db.execute("SELECT 1 FROM message_structure WHERE session_id=?", (sid,)).fetchone():
                raise SessionNotReady("No replayable messages")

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
            db.create_function("relocate", 1, lambda raw: _relocate(raw, roots, destination, retained))
            for table, column in (
                ("agent_messages", "message_data"),
                ("chat_message_contents", "contents_json"),
                ("user_message_context", "context_json"),
            ):
                if table in tables:
                    db.execute(f"UPDATE {table} SET {column}=relocate({column}) WHERE {column} IS NOT NULL")

            # Rebuild offsets, hashes and prompt anchors when absolute archive
            # paths change length. Read each segment through its checksum guard.
            if point is None and archive.hidden_through:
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

            # A referenced compact dump can span the cut. Only publish rows
            # that also exist in the relocated replay, with images omitted.
            dump_rows = None
            if retained and any(path.match("history_*.jsonl") for path in retained):
                dump_rows = {
                    _dump_digest(replace_images(json.loads(raw)))
                    for (raw,) in db.execute("SELECT message_data FROM agent_messages")
                }

        _copy_data(src_dir / "data", dst_dir / "data", roots, destination, retained, dump_rows)
        # Child IDs are local to the parent directory, including nested tasks.
        for child in src_dir.glob("*.db"):
            if children is not None and child.stem not in children:
                continue
            dst_dir.mkdir(exist_ok=True)
            _copy_database(
                child,
                dst_dir / child.name,
                roots,
                destination,
                None,
                children[child.stem] if children is not None else None,
            )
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


def fork_session(
    manager: SessionManager, source_id: str, target_id: str, display_name: str, *, fork_point: ForkPoint | None = None
) -> None:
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
        _copy_database(source, staged, roots, resources, display_name, fork_point)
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
