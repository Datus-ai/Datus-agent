"""Stateless, user-scoped history windows and on-demand tool content.

Cursors address persisted SQLite rows, never process-local caches, so requests
can move between replicas sharing the session volume. Model input is untouched.
"""

import base64
import hashlib
import json
import sqlite3
import uuid
from collections import Counter, deque
from contextlib import ExitStack
from itertools import chain, islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Optional

from datus.api.models.cli_models import ChatHistoryPageData
from datus.models.history_archive import (
    TASK_CALL_SHADOWED,
    TASK_CHILD_UNAVAILABLE,
    HistoryArchive,
    HistoryArchiveReadError,
    task_child_session_id,
    user_prompt,
)
from datus.models.session_manager import (
    SessionManager,
    session_read_snapshot,
)
from datus.utils.artifact_output import session_user_scope
from datus.utils.message_utils import COMPACT_RESUME_MARKER
from datus.utils.session_read_timing import read_stage

if TYPE_CHECKING:
    from datus.api.services.chat_service import ChatService


class HistoryChangedError(ValueError):
    """A compact/rewind invalidated the cursor or stored content."""


def _encode(value: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(value, separators=(",", ":")).encode()).decode().rstrip("=")


def _decode(token: str) -> dict:
    if len(token) > 2048:
        raise ValueError("Invalid history reference")
    try:
        value = json.loads(base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)))
    except (ValueError, UnicodeError) as exc:
        raise ValueError("Invalid history reference") from exc
    if not isinstance(value, dict) or value.get("v") != 1:
        raise ValueError("Invalid history reference")
    return value


def _db_path(manager: SessionManager, session_id: str) -> Path:
    manager._validate_session_id(session_id)
    root = Path(manager.session_dir).resolve()
    path = (root / f"{session_id}.db").resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError("Session not found")
    return path


def subagent_run_offsets(
    manager: SessionManager, session_id: str, start_id: int, *, read_conn: sqlite3.Connection | None = None
) -> dict[str, int] | None:
    """Count earlier child runs, or return None if an earlier result cannot be attributed."""
    path = _db_path(manager, session_id)
    with session_read_snapshot(path, read_conn) as conn:
        archive = HistoryArchive(conn, path, session_id)
        counts: Counter[str] = Counter()
        indexed_events = ""
        if archive.hidden_through:
            counts.update(
                dict(
                    conn.execute(
                        "SELECT child_id,COUNT(*) FROM chat_history_tasks "
                        "WHERE session_id=? AND message_id<? AND child_id NOT IN ('',?,?) GROUP BY child_id",
                        (session_id, start_id, TASK_CHILD_UNAVAILABLE, TASK_CALL_SHADOWED),
                    )
                )
            )
            indexed_events = (
                " UNION ALL SELECT message_id,-1,call_id,child_id IS NULL AND (message_id,call_id) NOT IN ("
                "SELECT json_extract(value,'$[0]'),json_extract(value,'$[1]') FROM json_each(:settled_calls)"
                "),NULL FROM chat_history_tasks "
                "WHERE session_id=:session AND message_id<:before AND call_id!=''"
            )

        def task_outputs() -> Iterator[Any]:
            # A legacy result or superseding call closes only that indexed occurrence.
            settled_calls = []
            for row_id, call_id, tool_name, output in archive.unindexed_task_events(start_id):
                settled_calls.append((row_id, call_id))
                if tool_name is None:
                    yield output
            # Match each result to the preceding event for its call ID. Keep result
            # bodies out of the ordering step and extract only those paired to a task.
            rows = conn.execute(
                "WITH live AS (SELECT id,message_data FROM agent_messages "
                "WHERE session_id=:session AND id>:hidden AND id<:before), "
                "events(id,position,call_id,task_call,output_path) AS ("
                "SELECT id,-1,json_extract(message_data,'$.call_id'),"
                "json_extract(message_data,'$.type')='function_call' AND json_extract(message_data,'$.name')='task',"
                "CASE WHEN json_extract(message_data,'$.type')='function_call_output' THEN '$.output' END "
                "FROM live WHERE json_extract(message_data,'$.type') IN ('function_call','function_call_output') "
                "UNION ALL SELECT live.id,CAST(b.key AS INTEGER),"
                "CASE WHEN json_extract(b.value,'$.type')='tool_use' THEN json_extract(b.value,'$.id') "
                "ELSE json_extract(b.value,'$.tool_use_id') END,"
                "json_extract(b.value,'$.type')='tool_use' AND json_extract(b.value,'$.name')='task',"
                "CASE WHEN json_extract(b.value,'$.type')='tool_result' THEN '$.content['||b.key||'].content' END "
                "FROM live,json_each(message_data,'$.content') b "
                "WHERE b.type='object' AND json_type(message_data,'$.content')='array' AND ("
                "(json_extract(message_data,'$.role')='assistant' AND json_extract(b.value,'$.type')='tool_use') OR "
                "(json_extract(message_data,'$.role')='user' AND json_extract(b.value,'$.type')='tool_result'))"
                + indexed_events
                + "), paired AS ("
                "SELECT id,output_path,LAG(task_call) OVER (PARTITION BY call_id ORDER BY id,position) AS after_task "
                "FROM events WHERE call_id IS NOT NULL AND call_id!='') "
                "SELECT json_extract(live.message_data,paired.output_path) FROM paired "
                "JOIN live ON live.id=paired.id WHERE paired.after_task AND paired.output_path IS NOT NULL",
                {
                    "session": session_id,
                    "hidden": archive.hidden_through or 0,
                    "before": start_id,
                    "settled_calls": json.dumps(settled_calls),
                },
            )
            yield from (raw for (raw,) in rows)

        archive_dir = Path(manager.session_dir).resolve() / session_id / "data"
        try:
            for raw in task_outputs():
                child = task_child_session_id(raw, archive_dir=archive_dir)
                if child == TASK_CHILD_UNAVAILABLE:
                    return None
                if child:
                    counts[child] += 1
        except HistoryArchiveReadError:
            # Off-page task data only affects whether child runs can be attributed.
            return None
        return dict(counts)


def _live_user_turn_ids(conn: sqlite3.Connection, session_id: str, snapshot: int, *, after: int = 0) -> Iterator[int]:
    # Exclude native tool-result bodies in SQLite and only fetch message_data
    # when a row could decode to a synthetic compact-resume marker.
    rows = conn.execute(
        "SELECT id,"
        "CASE WHEN INSTR(message_data,?)>0 OR INSTR(message_data,'\\u')>0 THEN message_data END "
        "FROM agent_messages WHERE session_id=? AND id>? AND id<=? "
        "AND json_extract(message_data,'$.role')='user' AND ("
        "json_type(message_data,'$.content')!='array' OR "
        "NOT EXISTS(SELECT 1 FROM json_each(message_data,'$.content') "
        "WHERE type='object' AND json_extract(value,'$.type')='tool_result') "
        "OR EXISTS(SELECT 1 FROM json_each(message_data,'$.content') "
        "WHERE type='object' AND json_extract(value,'$.type') IN ('text','input_text','output_text'))) ORDER BY id",
        (COMPACT_RESUME_MARKER, session_id, after, snapshot),
    )
    for row_id, raw in rows:
        if raw is None or user_prompt(json.loads(raw)) is not None:
            yield row_id


def _load_live_messages(conn: sqlite3.Connection, session_id: str, row_ids: list[int]) -> dict[int, str]:
    loaded: dict[int, str] = {}
    for offset in range(0, len(row_ids), 900):
        chunk = row_ids[offset : offset + 900]
        placeholders = ",".join("?" for _ in chunk)
        rows = conn.execute(
            f"SELECT id,message_data FROM agent_messages WHERE session_id=? AND id IN ({placeholders})",
            (session_id, *chunk),
        )
        loaded.update(rows)
    return loaded


def _turn_entries(archive: HistoryArchive, snapshot: int) -> Iterator[tuple[int, str | None, str | None]]:
    for row_id, digest, text, _ in archive.archived_anchors(snapshot):
        yield row_id, digest, text
    for row_id in _live_user_turn_ids(archive.conn, archive.session_id, snapshot, after=archive.hidden_through or 0):
        yield row_id, None, None


def subagent_run_window(manager: SessionManager, session_id: str, skip: int, count: int) -> Optional[tuple[int, int]]:
    """Resolve prompt boundaries without fetching off-page tool bodies."""
    path = _db_path(manager, session_id)
    with session_read_snapshot(path) as conn:
        archive = HistoryArchive(conn, path, session_id)
        snapshot = archive.snapshot()
        anchors = _turn_entries(archive, snapshot)
        first = next(anchors, None)
        prefix = archive.implicit_run_start(first[0] if first else snapshot + 1)
        starts = chain(
            [prefix] if prefix is not None else [],
            [first[0]] if first else [],
            (anchor[0] for anchor in anchors),
        )
        markers = list(islice(starts, skip, skip + count + 1))
        if not markers:
            return None
        return markers[0], markers[count] - 1 if len(markers) > count else snapshot


def _window(
    manager: SessionManager,
    session_id: str,
    limit: int,
    cursor: Optional[str],
    turn: Optional[int],
    *,
    read_conn: sqlite3.Connection | None = None,
):
    path = _db_path(manager, session_id)
    with session_read_snapshot(path, read_conn) as conn:
        archive = HistoryArchive(conn, path, session_id)
        snapshot = archive.snapshot()
        before = snapshot + 1
        expected_anchor: Any = None
        if cursor and turn is not None:
            raise ValueError("Use either a cursor or a target turn")
        if cursor:
            saved = _decode(cursor)
            if saved.get("s") != session_id:
                raise ValueError("Cursor belongs to another session")
            before, snapshot = saved.get("before"), saved.get("snapshot")
            if type(before) is not int or type(snapshot) is not int or not 1 <= before <= snapshot:
                raise ValueError("Invalid history cursor")
            expected_anchor = saved.get("anchor")
        if turn is not None and turn < 1:
            raise HistoryChangedError("The requested turn is no longer available")

        total = 0
        selected: list[tuple[int, str | None, str | None]] = []
        first_index = 1
        cursor_matched = False
        cursor_live_found = False

        if turn is not None:
            first_turn = ((turn - 1) // limit) * limit + 1
            last_turn = first_turn + limit - 1
            next_turn_id: int | None = None
            for entry in _turn_entries(archive, snapshot):
                total += 1
                if first_turn <= total <= last_turn:
                    selected.append(entry)
                elif total == last_turn + 1:
                    next_turn_id = entry[0]
            if turn > total:
                raise HistoryChangedError("The requested turn is no longer available")
            first_index = first_turn
            before = next_turn_id if next_turn_id is not None else snapshot + 1
        elif cursor:
            recent: deque[tuple[int, str | None, str | None]] = deque(maxlen=limit)
            before_count = 0
            for entry in _turn_entries(archive, snapshot):
                total += 1
                row_id, digest, _ = entry
                if row_id < before:
                    before_count += 1
                    recent.append(entry)
                elif row_id == before:
                    if digest is not None:
                        cursor_matched = digest == expected_anchor
                    else:
                        cursor_live_found = True
            if cursor_live_found:
                live_cursor = _load_live_messages(conn, session_id, [before]).get(before)
                cursor_matched = (
                    live_cursor is not None and hashlib.sha256(live_cursor.encode()).hexdigest() == expected_anchor
                )
            if not cursor_matched:
                raise HistoryChangedError("History changed; reload the latest messages")
            selected = list(recent)
            first_index = before_count - len(selected) + 1
        else:
            recent = deque(maxlen=limit)
            for entry in _turn_entries(archive, snapshot):
                total += 1
                recent.append(entry)
            selected = list(recent)
            first_index = total - len(selected) + 1

        if not selected:
            return ((1, snapshot) if not cursor and snapshot else None), False, None, total, []

        live_ids = [row_id for row_id, digest, _ in selected if digest is None]
        live_raw = _load_live_messages(conn, session_id, live_ids) if live_ids else {}

        first_id, first_digest, _ = selected[0]
        has_more = first_index > 1
        if has_more and first_digest is None:
            first_digest = hashlib.sha256(live_raw[first_id].encode()).hexdigest()
        next_cursor = (
            _encode(
                {
                    "v": 1,
                    "s": session_id,
                    "before": first_id,
                    "snapshot": snapshot,
                    "anchor": first_digest,
                }
            )
            if has_more
            else None
        )
        anchors = []
        for offset_idx, (row_id, digest, text) in enumerate(selected):
            if digest is None:
                prompt = user_prompt(json.loads(live_raw[row_id]))
                text = (prompt or "")[:160]
            anchors.append(
                {
                    "message_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{session_id}:{row_id}")),
                    "index": first_index + offset_idx,
                    "text": text,
                }
            )
        return (first_id, min(snapshot, before - 1)), has_more, next_cursor, total, anchors


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)


def _preview(value: Any, budget: int) -> Any:
    """Bound preview traversal as well as serialized size."""
    nodes = 200
    remaining = budget

    def visit(item: Any, depth: int):
        nonlocal nodes, remaining
        nodes -= 1
        if isinstance(item, str):
            text = item[: min(remaining, budget)]
            remaining -= len(text)
            return text + ("…" if len(text) < len(item) else "")
        if not isinstance(item, (dict, list)):
            return item
        if depth >= 6 or nodes <= 0 or remaining <= 0:
            return "…"
        if isinstance(item, list):
            result = []
            for child in item:
                if nodes <= 0 or remaining <= 0:
                    break
                result.append(visit(child, depth + 1))
            return result
        result = {}
        for key, child in item.items():
            if nodes <= 0 or remaining <= 0:
                break
            result[str(key)[:100]] = visit(child, depth + 1)
        return result

    return visit(value, 0)


def _value(part, field: str) -> Any:
    if field == "params" and part.type == "call-tool":
        return part.payload.get("toolParams")
    if field == "result" and part.type == "call-tool-result":
        result = part.payload.get("result") or {}
        body = result.get("result")
        if result.get("success"):
            return body
        error = result.get("error")
        if body is None or body == error or (isinstance(body, str) and body.strip() == error):
            return error
        # Failed tools can retain a separate, large body despite a short error.
        # Keep both in the downloadable content so neither bypasses truncation.
        return {"error": error, "result": body}
    raise ValueError("Invalid tool content field")


def get_history_page(
    service: "ChatService",
    session_id: str,
    user_id: Optional[str],
    limit: Optional[int],
    cursor: Optional[str],
    turn: Optional[int] = None,
    inline_chars: int = 8000,
):
    page_size = limit if limit is not None else 10
    inline_limit = inline_chars
    manager = SessionManager(session_dir=service._session_dir, scope=session_user_scope(service.agent_config, user_id))
    read_stage("stat")
    # Keep the snapshot alive for replay, but handle missing files only during page selection.
    with ExitStack() as stack:
        try:
            path = _db_path(manager, session_id)
            conn = stack.enter_context(session_read_snapshot(path))
            read_stage("window")
            window, has_more, next_cursor, total_turns, turns = _window(
                manager, session_id, page_size, cursor, turn, read_conn=conn
            )
        except FileNotFoundError:
            return ChatHistoryPageData()
        except sqlite3.OperationalError as exc:
            # A read-only open after unlink reports CANTOPEN instead of FileNotFoundError.
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_CANTOPEN and not path.exists():
                return ChatHistoryPageData()
            raise

        if not window:
            return ChatHistoryPageData()
        result = service.get_history(session_id, user_id, window=window, read_conn=conn)

    read_stage("preview")
    if not result.success or result.data is None:
        raise ValueError(result.errorMessage or "Unable to read history")
    messages = result.data.messages
    for message in messages:
        for index, part in enumerate(message.content):
            if part.type == "call-tool":
                part.payload["historyOnly"] = True
                # Review diffs belong to live calls, not read-only history.
                part.payload.pop("preview", None)
                field = "params"
            elif part.type == "call-tool-result":
                field = "result"
            else:
                continue
            original = _value(part, field)
            text = _text(original)
            if len(text) <= inline_limit:
                continue
            metadata = {
                "ref": _encode(
                    {
                        "v": 1,
                        "s": session_id,
                        "a": window[0],
                        "b": window[1],
                        "m": message.message_id,
                        "i": index,
                        "f": field,
                        "h": hashlib.sha256(text.encode()).hexdigest(),
                    }
                ),
                "preview": text[:inline_limit],
                "size_bytes": len(text.encode()),
            }
            if field == "params":
                part.payload["toolParams"] = _preview(original, inline_limit)
                part.payload["toolParamsHistoryContent"] = metadata
            else:
                envelope = part.payload["result"]
                if isinstance(part.payload.get("error"), str):
                    part.payload["error"] = part.payload["error"][:inline_limit]
                part.payload["shortDesc"] = str(part.payload.get("shortDesc", ""))[:500]
                envelope["historyContent"] = metadata
                if envelope.get("success"):
                    envelope["result"] = _preview(original, inline_limit)
                else:
                    if isinstance(envelope.get("error"), str):
                        envelope["error"] = envelope["error"][:inline_limit]
                    # Failed envelopes sometimes also retain the same raw result.
                    envelope["result"] = None
    return ChatHistoryPageData(
        messages=messages,
        execution_context=result.data.execution_context,
        display_name=result.data.display_name,
        has_more=has_more,
        next_cursor=next_cursor,
        total_turns=total_turns,
        turns=turns,
    )


def get_history_content(service: "ChatService", session_id: str, user_id: Optional[str], reference: str) -> str:
    locator = _decode(reference)
    start, end, index = locator.get("a"), locator.get("b"), locator.get("i")
    if locator.get("s") != session_id or any(type(n) is not int for n in (start, end, index)):
        raise ValueError("Invalid tool content reference")
    if not 1 <= start <= end or not 0 <= index < 100000:
        raise ValueError("Invalid tool content reference")
    manager = SessionManager(session_dir=service._session_dir, scope=session_user_scope(service.agent_config, user_id))
    _db_path(manager, session_id)
    history = service.get_history(session_id, user_id, window=(start, end))
    if not history.success or history.data is None:
        raise FileNotFoundError("Tool output is no longer available")
    for message in history.data.messages:
        if message.message_id == locator.get("m") and index < len(message.content):
            text = _text(_value(message.content[index], locator.get("f")))
            if hashlib.sha256(text.encode()).hexdigest() != locator.get("h"):
                raise HistoryChangedError("Tool output changed; reload the latest messages")
            return text
    raise FileNotFoundError("Tool output is no longer available")
