# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Opt-in real-DeepSeek /init tests on empty synthetic SQLite projects.

Run with DATUS_RUN_LIVE_INIT=1 and DEEPSEEK_API_KEY and CI_DEEPSEEK_MODEL_NAME.
No LLM, tool, node, storage or database implementation is mocked. This tests
the current scope, a continuous chat session, live metadata and supplemental business
knowledge across separate calls. DATUS_RUN_LIVE_INIT_SCALE=1 additionally enables a 20,000-table
catalog with ten selected tables. Neither fixture contains customer data.
"""

import asyncio
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from functools import wraps
from pathlib import Path

import pytest

from datus.cli.chat_commands import ChatCommands
from datus.cli.init_commands import InitCommands
from datus.configuration.agent_config import AgentConfig
from datus.utils.path_manager import reset_path_manager
from datus.utils.token_estimate import estimate_tokens
from tests.unit_tests.cli.test_chat_commands import MinimalCLI


@dataclass
class LiveInitRun:
    cli: MinimalCLI
    chat: ChatCommands
    nodes: list
    contexts: list
    workspace: Path
    report: dict
    report_path: Path
    metadata_checks: list


METRIC_PATTERN = r"\bsum(?:\s*\(\s*(?:[a-z_]+\.)?amount\s*\)|\s+of\s+(?:[a-z_]+\.)?amount\b)"


def write_live_report(path: Path, report: dict):
    """Redact provider credentials on every write, including follow-up runs."""
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    for name in ("DASHSCOPE_API_KEY", "QWEN_API_KEY", "DEEPSEEK_API_KEY"):
        if os.environ.get(name):
            rendered = rendered.replace(json.dumps(os.environ[name], ensure_ascii=False)[1:-1], "[REDACTED]")
    path.write_text(rendered)


def observe_live_calls(monkeypatch):
    """Collect metadata while preserving every real model call and response."""
    from datus.observability.model_call import ModelCall

    model_calls = []
    finish_call = ModelCall.finish

    def record_call(call, error=None):
        already_finished = call._finished
        try:
            return finish_call(call, error)
        finally:
            if not already_finished:
                fields = call.fields
                model_calls.append(
                    {
                        k: v
                        for k, v in fields.items()
                        if k.startswith("capacity_")
                        or k
                        in {
                            "model_call_id",
                            "model",
                            "model_impl",
                            "status",
                            "duration_ms",
                            "input_tokens",
                            "output_tokens",
                            "error_type",
                        }
                    }
                )

    monkeypatch.setattr(ModelCall, "finish", record_call)
    return model_calls


def observe_metadata_checks(monkeypatch):
    """Record actual live metadata results independently of model progress reports."""
    from datus.tools.func_tool.database import DBFuncTool

    checks = []
    for name in ("describe_table", "get_table_ddl"):
        original = getattr(DBFuncTool, name)

        def instrument(method, tool_name):
            @wraps(method)
            def observed(self, *args, **kwargs):
                result = method(self, *args, **kwargs)
                checks.append(
                    {
                        "tool": tool_name,
                        "table": kwargs.get("table_name", args[0] if args else ""),
                        "success": result.success == 1,
                    }
                )
                return result

            return observed

        monkeypatch.setattr(DBFuncTool, name, instrument(original, name))
    return checks


def observe_catalog_io(monkeypatch):
    """Time real catalog reads and result archival without replacing their behavior."""
    from datus.tools.db_tools.sqlite_connector import SQLiteConnector
    from datus.utils.result_pagination import SnapshotStore

    measurements = {"catalog_queries": [], "archive_writes": []}
    get_tables, save = SQLiteConnector.get_tables, SnapshotStore.save

    def read_catalog(connector, *args, **kwargs):
        started = time.monotonic()
        result = get_tables(connector, *args, **kwargs)
        measurements["catalog_queries"].append(
            {"table_count": len(result), "seconds": round(time.monotonic() - started, 6)}
        )
        return result

    def save_result(store, tool, payload, scope, query):
        started = time.monotonic()
        result = save(store, tool, payload, scope, query)
        elapsed = time.monotonic() - started
        body = payload
        measurements["archive_writes"].append(
            {
                "result_id": result,
                "bytes": len(json.dumps(payload).encode("utf-8")),
                "items": len(body) if isinstance(body, list) else None,
                "seconds": round(elapsed, 6),
            }
        )
        return result

    monkeypatch.setattr(SQLiteConnector, "get_tables", read_catalog)
    monkeypatch.setattr(SnapshotStore, "save", save_result)
    return measurements


@pytest.mark.nightly
@pytest.mark.product_e2e
@pytest.mark.timeout(900)
@pytest.mark.skipif(os.environ.get("DATUS_RUN_LIVE_INIT") != "1", reason="Explicit live init opt-in required")
def test_scoped_init_supplements_existing_documents(tmp_path, monkeypatch, request):
    run = _run_deepseek_init(tmp_path, monkeypatch, request)
    crm = (run.workspace / "knowledge/crm.md").read_text()
    before = len(run.nodes)
    before_checks = len(run.metadata_checks)
    rule = "Booked orders require settled payment before invoicing."
    (run.workspace / "invoicing.md").write_text(rule + "\n")
    InitCommands(run.cli).cmd_init(
        "Only orders in sales. Read existing knowledge/sales.md for context. "
        "Add the invoicing rule from invoicing.md, summarize it clearly and cite the source. "
        "Preserve existing purpose, metrics and SQL filters. "
        "Do not inspect customers or unrelated_events."
    )
    second = run.contexts[-1]
    run.report["second_scope"] = {
        "status": second.state["status"],
        "metadata_checks": run.metadata_checks[before_checks:],
        "new_sessions": len(run.nodes) - before,
        "outputs": list(second.state["outputs"]),
    }
    write_live_report(run.report_path, run.report)
    assert second is not run.contexts[0] and second.state["status"] == "returned", run.report["second_scope"]
    assert all(c["table"].split(".")[-1] == "orders" for c in run.metadata_checks[before_checks:])
    assert len(run.nodes) == before and run.chat.current_node is run.nodes[0]
    text = (run.workspace / "knowledge/sales.md").read_text()
    assert "settled" in text.lower() and "invoic" in text.lower() and "invoicing.md" in text
    assert re.search(METRIC_PATTERN, text.replace("`", ""), re.I) and "booked" in text.lower()
    assert (run.workspace / "knowledge/crm.md").read_text() == crm
    assert "knowledge/crm" in (run.workspace / "AGENTS.md").read_text()
    assert not (run.workspace / ".datus/init").exists()
    assert getattr(run.chat.current_node, "_init_context", None) is None
    # No local count refuses a request, so what the provider measured must fit.
    checked_calls = [c for c in run.report["model_calls"] if "capacity_input_limit" in c]
    assert checked_calls and all(c["input_tokens"] <= c["capacity_input_limit"] for c in checked_calls)


@pytest.mark.nightly
@pytest.mark.product_e2e
@pytest.mark.timeout(1200)
@pytest.mark.skipif(os.environ.get("DATUS_RUN_LIVE_INIT_SCALE") != "1", reason="Explicit live scale opt-in required")
def test_init_large_catalog_in_one_loop(tmp_path, monkeypatch, request):
    run = _run_deepseek_init(tmp_path, monkeypatch, request, scale=True)
    # Review a draft of the selected catalog in the session's virtual /tmp.
    # The live workspace and archived 20k-table inventory must stay distinct.
    from datus.tools.func_tool.filesystem_tools import FilesystemFuncTool

    scratch = tmp_path / "review"
    scratch.mkdir()
    files = FilesystemFuncTool(root_path=str(run.workspace), strict=True, session_tmp_dir=scratch, map_virtual_tmp=True)
    selection = "\n".join(run.report["requested_tables"])
    draft = "/tmp/catalog/selection.txt"
    assert files.write_file(draft, "Draft\n" + selection).success == 1
    assert files.edit_file(draft, "Draft", "Reviewed").success == 1
    assert files.glob("catalog/*.txt", "/tmp").result["files"] == [draft]
    assert files.grep("^Reviewed$", "/tmp").result["matches"] == [{"file": draft, "line": 1, "content": "Reviewed"}]
    assert files.read_file(draft).result == "Reviewed\n" + selection
    assert "Keep this user-owned instruction verbatim." in files.read_file(str(run.workspace / "AGENTS.md")).result
    assert not (run.workspace / "catalog/selection.txt").exists()
    checked = {c["table"].split(".")[-1] for c in run.metadata_checks if c["success"]}
    assert set(run.report["requested_tables"]) <= checked, "The requested per-table structure checks must actually run"
    archives = run.report["archives"]
    assert any(a["sections"].get("items") == 20000 for a in archives), "Preserve the full table catalog"
    assert any(a["tokens"] > 65536 for a in archives), "The raw catalog must exceed the configured window"
    model_calls = run.report["model_calls"]
    checked_calls = [c for c in model_calls if "capacity_input_tokens" in c]
    assert checked_calls, "Capture actual request capacity evidence"
    # The local estimate leans high; the provider's own count is what must fit.
    assert all(c["input_tokens"] <= c["capacity_input_limit"] for c in checked_calls)
    assert not any(c.get("error_type") for c in model_calls), "No provider or local model-call errors"


def _run_deepseek_init(tmp_path, monkeypatch, request, *, scale=False):
    key_name = "DEEPSEEK_API_KEY"
    if not os.environ.get(key_name):
        pytest.fail("Set DEEPSEEK_API_KEY")
    # Tests are isolated from the user's workspace and external tracing.
    monkeypatch.chdir(tmp_path)
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST", "LANGFUSE_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    reset_path_manager()
    from agents import set_tracing_disabled

    set_tracing_disabled(True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    database = tmp_path / "fixture.sqlite"
    order_tables = ["orders", *([f"orders_{i:02d}" for i in range(1, 9)] if scale else [])]
    core_tables = [*order_tables, "customers"]
    catalog_size = 20000 if scale else 3
    fixture_started = time.monotonic()
    with sqlite3.connect(database) as connection:
        connection.executescript(
            "CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT);"
            "CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), "
            "amount NUMERIC, status TEXT, created_at TEXT);"
            "CREATE TABLE unrelated_events(id INTEGER PRIMARY KEY, payload TEXT);"
        )
        for table in order_tables[1:]:
            wide_columns = "," + ",".join(f"attribute_{i:03d} TEXT" for i in range(501)) if table == "orders_08" else ""
            connection.execute(
                f"CREATE TABLE {table}(id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), "
                f"amount NUMERIC, status TEXT, created_at TEXT{wide_columns})"
            )
        for i in range(catalog_size - len(core_tables) - 1):
            connection.execute(
                f"CREATE TABLE tenant_{i:05d}_archive_ledger_event_snapshots"
                "(id INTEGER PRIMARY KEY, tenant_id INTEGER, entity_code TEXT, amount NUMERIC, "
                "status TEXT, created_at TEXT, updated_at TEXT, source_system TEXT)"
            )
    (workspace / "README.md").write_text(
        "# Synthetic order reporting test project\n"
        "This is a constructed empty database, not customer data.\n"
        "orders records booked customer purchases for sales reporting.\n"
        "orders grain: one row per order according to the documented contract.\n"
        "customers is the customer directory used to label orders.\n"
        "customers grain: one row per customer according to the documented contract.\n"
        "All business timestamps use UTC.\n"
        "The booked revenue metric is defined by metrics.sql; its alias is order_revenue.\n"
        f"Only {', '.join(order_tables)} (sales domain) and customers (crm domain) are core scope.\n"
        "The unrelated_events table is outside this init scope.\n"
        + "".join(
            f"{table} records booked customer purchases for sales reporting.\n"
            f"{table} grain: one row per order according to the documented contract.\n"
            for table in order_tables[1:]
        )
    )
    (workspace / "metrics.sql").write_text(
        "SELECT SUM(o.amount) AS order_revenue FROM orders o WHERE o.status = 'booked';\n"
        "SELECT o.id, c.name FROM orders o JOIN customers c ON o.customer_id = c.id;\n"
        + "".join(
            f"SELECT SUM(o.amount) AS order_revenue_{table[-2:]} FROM {table} o WHERE o.status = 'booked';\n"
            for table in order_tables[1:]
        )
    )
    (workspace / "AGENTS.md").write_text("# User instructions\nKeep this user-owned instruction verbatim.\n")
    model = os.environ["CI_DEEPSEEK_MODEL_NAME"]
    config = AgentConfig(
        nodes={},
        home=str(tmp_path / "home"),
        project_name="synthetic-init-live",
        project_root=str(workspace),
        target="live",
        models={
            "live": {
                "type": "deepseek",
                "model": model,
                "api_key": "${" + key_name + "}",
                "base_url": "https://api.deepseek.com",
                "context_length": 65536,
                "max_tokens": 8192,
                "enable_thinking": False,
                "max_retry": 1,
                "temperature": 0,
            }
        },
        services={
            "datasources": {
                "fixture": {
                    "type": "sqlite",
                    "uri": str(database),
                    "name": "fixture",
                    "default": True,
                    "read_only": True,
                }
            }
        },
        agentic_nodes={
            "chat": {
                "model": "live",
                "system_prompt": "chat",
                "workspace_root": str(workspace),
                "tools": "db_tools.*,filesystem_tools.*,skills.*",
            }
        },
        observability={"tracing": {"enabled": False}},
    )
    from datus.tools.permission.profiles import get_profile

    config.permissions_config = get_profile("auto")
    config.current_datasource = "fixture"
    from datus.utils.loggings import configure_logging

    configure_logging(
        level="WARNING",
        console_output=False,
        log_dir=str(tmp_path / "logs"),
        agent_config=config,
        redact={"enabled": True, "patterns": [re.escape(os.environ[key_name])]},
    )
    model_calls = observe_live_calls(monkeypatch)
    catalog_io = observe_catalog_io(monkeypatch)
    metadata_checks = observe_metadata_checks(monkeypatch)
    runner = asyncio.Runner()

    def cleanup():
        from datus.storage.registry import clear_storage_registry
        from datus.tools.db_tools.db_manager import set_db_manager_factory

        runner.close()
        set_db_manager_factory(None)
        clear_storage_registry()
        reset_path_manager()

    request.addfinalizer(cleanup)

    class PersistentCLI(MinimalCLI):
        """Match the real CLI's persistent background loop across ordinary chat turns."""

        def run_on_bg_loop(self, coro, **_kwargs):
            return runner.run(coro)

    cli = PersistentCLI(config)
    chat = ChatCommands(cli)
    cli.chat_commands = chat
    original_factory, nodes = chat._create_new_node, []

    def record_node(*args, **kwargs):
        node = original_factory(*args, **kwargs)
        nodes.append(node)
        return node

    chat._create_new_node = record_node
    contexts = []
    original_execute = chat.execute_chat_command

    def capture_context(*args, **kwargs):
        if kwargs.get("init_context") is not None:
            contexts.append(kwargs["init_context"])
        return original_execute(*args, **kwargs)

    chat.execute_chat_command = capture_context
    started = time.monotonic()
    InitCommands(cli).cmd_init(
        (
            "First call list_tables with include_views=false once to confirm the catalog. "
            "Do not paginate the unrelated tables. Initialize all of " + ", ".join(order_tables) + " in sales "
            "and customers in crm. Check the structure of every named table and document relevant differences. "
            if scale
            else "Only orders in sales and customers in crm. Write the sales guidance to knowledge/sales.md, "
            "write customer guidance to knowledge/crm.md, and link both documents from AGENTS.md. "
        )
        + "Read README.md and metrics.sql. "
        "Document useful order and customer guidance, including order_revenue and its booked filter. "
        "In the published guidance, cite README.md for both sales and CRM, and metrics.sql for sales. "
        "Use the exact filenames including extensions, even when citing line numbers. "
        "Summarize with source references and note important unknowns. Do not inspect unrelated_events."
    )
    context = contexts[0]
    state = context.state
    archives = []
    for node in nodes:
        store = getattr(node, "_tool_result_store", None)
        if store is not None:
            for path in (store.root.parent / "result_snapshots").glob("*.json"):
                metadata = json.loads(path.read_text())
                payload = metadata["payload"]
                archives.append(
                    {
                        "session": node.session_id,
                        "sections": {"items": len(payload)} if isinstance(payload, list) else {},
                        "bytes": path.stat().st_size,
                        "tokens": estimate_tokens(json.dumps(payload)),
                    }
                )
    report = {
        "model": model,
        "context_length": 65536,
        "max_turns": nodes[0].max_turns if nodes else None,
        "dataset": f"constructed empty SQLite; {catalog_size} tables, {len(core_tables)} selected",
        "fixture_seconds": round(started - fixture_started, 2),
        "database_bytes": database.stat().st_size,
        "wide_table_columns": 506 if scale else None,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "status": state["status"],
        "requested_tables": core_tables,
        "sessions": [n.session_id for n in nodes],
        "outputs": list(state["outputs"]),
        "stop_reason": state.get("stop_reason"),
        "metadata_checks": metadata_checks,
        "todos": nodes[0].plan_tool.todo_list().model_dump() if nodes else None,
        "catalog_io": catalog_io,
        "model_calls": model_calls,
        "archives": archives,
        "workspace": str(workspace),
        "node_results": [
            {
                "success": getattr(n.result, "success", None),
                "error": str(getattr(n.result, "error", ""))[:1000],
                "response": str(getattr(n.result, "response", ""))[:1000],
            }
            for n in nodes
        ],
        "actions": [
            {"type": a.action_type, "status": str(a.status), "output": str(a.output)[:1200]}
            for n in nodes
            for a in n.actions
            if "error" in str(a.status).lower() or "fail" in str(a.status).lower()
        ],
    }
    report_path = Path(os.environ.get("DATUS_LIVE_INIT_REPORT", str(tmp_path / "report.json")))
    write_live_report(report_path, report)
    assert state["status"] == "returned", f"Init execution stopped: {report}; console: {cli.console.file.getvalue()}"
    assert len(nodes) == 1 and chat.current_node is nodes[0]
    knowledge_files = [path for path in (workspace / "knowledge").rglob("*.md") if path.name != "pending-questions.md"]
    assert knowledge_files, "Publish useful knowledge, not only pending questions"
    if scale:
        # Knowledge organization is model-owned; assess published content even
        # when related domains share a document. Pending questions are not facts.
        published = "\n".join(path.read_text() for path in [workspace / "AGENTS.md", *knowledge_files])
        sales = crm = published
    else:
        sales = (workspace / "knowledge/sales.md").read_text()
        crm = (workspace / "knowledge/crm.md").read_text()
    # The knowledge may express the same definition as SQL or concise prose.
    assert re.search(METRIC_PATTERN, sales.replace("`", ""), re.I), "The revenue formula must be documented"
    assert "booked" in sales.lower() and "order_revenue" in sales
    assert "README.md" in sales and "metrics.sql" in sales
    assert "customers" in crm.lower() and "README.md" in crm
    assert "Keep this user-owned instruction verbatim." in (workspace / "AGENTS.md").read_text()
    assert len((workspace / "AGENTS.md").read_text().splitlines()) <= 200
    transcript = runner.run(nodes[0]._session.get_items())
    tool_names = {item.get("name") for item in transcript if item.get("type") == "function_call"}
    assert not {"execute_sql", "bash", "task", "confirm_plan"} & tool_names
    assert not (workspace / ".datus/init").exists()
    assert chat.current_node is nodes[0]
    assert getattr(chat.current_node, "_init_context", None) is None
    return LiveInitRun(cli, chat, nodes, contexts, workspace, report, report_path, metadata_checks)
