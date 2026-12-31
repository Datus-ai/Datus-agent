"""Integration of tool envelopes with user-scoped SQLite history, compaction and forks."""

import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from datus.api.services.chat_insight import get_chat_queries
from datus.api.services.chat_service import ChatService
from datus.models.session_fork import ForkPoint, fork_session
from datus.models.session_manager import SessionManager
from datus.tools.func_tool.base import QueryToolResult
from datus.utils.tool_archive import ToolArchive


@pytest.mark.asyncio
@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("native", [False, True])
async def test_only_selected_successful_reads_survive_a_prefix_fork(tmp_path, compact, native):
    service = ChatService(SimpleNamespace(session_dir=str(tmp_path)))
    manager = SessionManager(session_dir=str(tmp_path), scope="alice")
    session = manager.get_session("source")
    context = {"datasource": "shop", "catalog": "retail", "database": "shop_a", "schema": "public"}
    query = QueryToolResult(row_count=3, result="private rows", execution_context={**context, "other": "private"})
    metric = QueryToolResult(row_count=1, result="irrelevant", metric_definitions={"orders": {"expr": "count(id)"}})
    arguments = {"metrics": ["orders"], "dimensions": ["day"], "where": "active = true"}
    if native:
        metric = QueryToolResult(result="rows: 1", execution_context=context)
        arguments = {
            "metrics": ["orders.revenue"],
            "group_by": ["orders.region"],
            "where_sql": "active = true",
            "time_range": {"start": "2025-01-01"},
            "calendar": "retail",
            "having": "orders.revenue > 10",
            "order_by": ["-orders.revenue"],
            "limit": 5,
        }
    metric_output = metric.model_dump_json()
    failed = QueryToolResult(success=0)
    sql = "WITH t AS (SELECT * FROM orders) SELECT * FROM t"
    output = str(query.model_dump())
    if compact:
        directory = Path(manager.session_dir) / "source" / "data"
        metric_output = ToolArchive("test", "source", base_dir=directory).archive(metric_output, 2, "output")
        output = ToolArchive("test", "source", base_dir=directory).archive(output, 1, "output")
    try:
        await session.add_items(
            [
                {"role": "user", "content": "sales"},
                {"type": "function_call", "name": "execute_sql", "call_id": "a", "arguments": json.dumps({"sql": sql})},
                {"type": "function_call_output", "call_id": "a", "output": output},
                {"role": "assistant", "content": "sales chart"},
                {"role": "user", "content": "metrics"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "b",
                            "name": "query_metrics",
                            "input": arguments,
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "b",
                            "content": [{"type": "text", "text": metric_output}],
                        }
                    ],
                },
                {
                    "type": "function_call",
                    "name": "execute_sql",
                    "call_id": "c",
                    "arguments": json.dumps({"sql": "SELECT 2"}),
                },
                {"type": "function_call_output", "call_id": "c", "output": failed.model_dump_json()},
                {"role": "assistant", "content": "metrics chart"},
            ]
        )
        if compact:
            await session.replace_items([{"role": "assistant", "content": "summary"}])
        ids = [metric.query_id, query.query_id, failed.query_id]
        rows = get_chat_queries(service, "source", "alice", ids)
        assert [row["query_id"] for row in rows] == ids[:2]
        assert rows[0]["metric_query"] == arguments
        assert rows[0]["row_count"] == metric.row_count
        assert rows[0].get("execution_context") == metric.execution_context
        assert rows[0]["metric_definitions"] == metric.metric_definitions
        assert rows[1]["tables"] == ["orders"]
        assert rows[1]["sql"] == sql
        assert rows[1]["datasource"] == "shop"
        assert rows[1]["execution_context"] == context
        assert "private rows" not in json.dumps(rows)
        fork_session(
            manager, "source", "copy", "first", fork_point=ForkPoint(1, str(uuid.uuid5(uuid.NAMESPACE_URL, "source:1")))
        )
        assert get_chat_queries(service, "copy", "alice", ids) == rows[1:]
        with pytest.raises(FileNotFoundError):
            get_chat_queries(service, "source", "bob", ids)
        with pytest.raises(ValueError, match="Invalid query IDs"):
            get_chat_queries(service, "source", "alice", ["../escape"])
    finally:
        manager.close_all_sessions()
