# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Resolve chart query references from an owned conversation, without replaying tools."""

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

from datus.api.services.history_pagination import _db_path
from datus.models.history_archive import HistoryArchive, _archived_task_output, _tool_events, user_prompt
from datus.models.session_manager import SessionManager, session_read_snapshot
from datus.schemas.database_context import DatabaseExecutionContext
from datus.utils.artifact_insight import query_lineage
from datus.utils.artifact_output import session_user_scope
from datus.utils.sql_utils import looks_like_sql_file_ref
from datus.utils.tool_result_store import parse_result

if TYPE_CHECKING:
    from datus.api.services.chat_service import ChatService


def _output(raw: Any, directory: Path, requested: set[str]) -> dict:
    if isinstance(raw, list):
        raw = "".join(str(b.get("text", "")) for b in raw if isinstance(b, dict) and b.get("type") == "text")
    if isinstance(raw, str) and raw.startswith("[DATUS_ARCHIVED]"):
        raw = _archived_task_output(raw, directory)
    if isinstance(raw, str) and not any(key in raw for key in requested):
        return {}
    value = parse_result(raw)
    return value if isinstance(value, dict) else {}


def _queries(archive: HistoryArchive, directory: Path, requested: set[str]) -> Iterator[dict]:
    """Join tool calls to outputs in history order. Native providers use content blocks."""
    pending: dict[str, tuple[str, dict]] = {}
    for _, raw, created, _ in archive.rows(1, archive.snapshot()):
        item = json.loads(raw)
        if user_prompt(item) is not None:
            pending.clear()
        for call_id, name, output in _tool_events(item):
            if not isinstance(call_id, str) or not call_id:
                continue
            if name is not None:
                pending.pop(call_id, None)
                if name in ("execute_sql", "query_metrics"):
                    args = item.get("arguments")
                    if item.get("type") != "function_call":
                        args = next(
                            (b.get("input") for b in item["content"] if isinstance(b, dict) and b.get("id") == call_id),
                            None,
                        )
                    args = parse_result(args)
                    if isinstance(args, dict):
                        pending[call_id] = name, args
                continue

            call = pending.pop(call_id, None)
            if not call:
                continue
            result = _output(output, directory, requested)
            query_id = result.get("query_id")
            if not isinstance(query_id, str) or query_id not in requested or result.get("success") != 1:
                continue
            tool, args = call
            raw_context = result.get("execution_context")
            context = DatabaseExecutionContext.from_mapping(
                raw_context if isinstance(raw_context, dict) else {}
            ).to_dict()
            source = context.get("datasource") or args.get("datasource")
            query = dict(query_id=query_id, executed_at=created, row_count=result.get("row_count"), datasource=source)
            if context:
                query["execution_context"] = context
            if tool == "execute_sql":
                sql = args.get("sql")
                if not isinstance(sql, str) or not sql.strip():
                    continue
                # Never open a mutable workspace file or substitute policy-expanded SQL.
                statement = None if looks_like_sql_file_ref(sql.strip()) else sql
                lineage = query_lineage(statement, None, source)
                yield dict(
                    query, source_kind="sql", sql=statement, tables=lineage.tables, lineage_status=lineage.status
                )
            elif not args.get("dry_run") and not args.get("result_id") and args.get("metrics"):
                for key in ("metrics", "dimensions", "order_by"):
                    if isinstance(args.get(key), str):
                        args[key] = [args[key]]
                fields = (
                    "metrics",
                    "group_by",
                    "where_sql",
                    "time_range",
                    "having",
                    "calendar",
                    "dimensions",
                    "time_start",
                    "time_end",
                    "time_granularity",
                    "where",
                    "limit",
                    "order_by",
                    "params",
                )
                yield dict(
                    query,
                    source_kind="metric",
                    metric_query={k: args[k] for k in fields if args.get(k) is not None},
                    metric_definitions=result.get("metric_definitions", {}),
                )


def get_chat_queries(service: "ChatService", session_id: str, user_id: str, query_ids: list[str]) -> list[dict]:
    """IDs select recorded successful reads in this session only. Never fall back to a different query."""
    if not 1 <= len(query_ids) <= 8 or any(not re.fullmatch(r"q_[0-9a-f]{12}", q) for q in query_ids):
        raise ValueError("Invalid query IDs")
    manager = SessionManager(session_dir=service._session_dir, scope=session_user_scope(service.agent_config, user_id))
    path = _db_path(manager, session_id)
    directory = Path(manager.session_dir).resolve() / session_id / "data"
    wanted = set(query_ids)
    found = {}
    with session_read_snapshot(path) as conn:
        archive = HistoryArchive(conn, path, session_id)
        for query in _queries(archive, directory, wanted):
            key = query["query_id"]
            found[key] = query
            wanted.remove(key)
            if not wanted:
                break
    return [found[key] for key in dict.fromkeys(query_ids) if key in found]
