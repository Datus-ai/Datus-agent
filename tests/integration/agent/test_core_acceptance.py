"""Core product journeys through production models, SDK, tools and storage."""

import ast
import asyncio
import json
import sqlite3
import threading
import time
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from datus.agent.node.chat_agentic_node import ChatAgenticNode
from datus.schemas.action_history import ActionHistoryManager, ActionStatus
from datus.schemas.chat_agentic_node_models import ChatNodeInput
from datus.tools.db_tools.db_manager import DBManager
from datus.tools.func_tool.database import DBFuncTool
from datus.utils.path_manager import reset_path_manager
from tests.helpers.product_acceptance import ModelServer, answer, isolated_connectors, product_config, tool_call

pytestmark = [pytest.mark.acceptance, pytest.mark.timeout(30)]


@pytest.fixture
def product(tmp_path, monkeypatch):
    reset_path_manager()
    with isolated_connectors(), ModelServer().running() as server:
        config = product_config(tmp_path, server.url)
        config.current_datasource = "sales"
        monkeypatch.chdir(config.project_root)
        yield config, server
    reset_path_manager()


async def run_chat(config, message, *, node=None, max_turns=12):
    node = node or ChatAgenticNode(
        node_id="core",
        description="Core product acceptance",
        node_type="chat",
        agent_config=config,
        execution_mode="workflow",
    )
    node.input = ChatNodeInput(user_message=message, max_turns=max_turns)
    actions = [action async for action in node.execute_stream(ActionHistoryManager())]
    assert node.result.success, node.result.error
    assert actions[-1].status == ActionStatus.SUCCESS
    return node, actions


@pytest.mark.asyncio
async def test_chat_stream_reaches_model_and_completes(product):
    config, server = product
    server.enqueue(answer("I can explore your data and answer questions."))
    node, _ = await run_chat(config, "What can you help me with?")
    assert "explore" in node.result.response
    assert server.requests[0]["stream"] is True
    offered = {tool["function"]["name"] for tool in server.requests[0]["tools"]}
    assert {"execute_sql", "list_tables", "describe_table"} <= offered


@pytest.mark.asyncio
async def test_decision_task_reopens_frozen_model_with_selected_connection(product):
    from copy import deepcopy

    from datus.agent.node.decision_analysis_agentic_node import DecisionAnalysisAgenticNode
    from datus.agent.node.node import Node
    from datus.agent.node.node_factory import create_interactive_node, create_node_input

    config, server = product
    config.models["alternate"] = deepcopy(config.active_model())
    config.models["alternate"].model = "decision-alternate"
    config.target = "alternate"
    config.agentic_nodes = {
        "decision_analysis": {
            "node_class": "decision_analysis",
            "decision_context": {
                "description": "Review branch operations",
            },
        }
    }
    root = Path(config.project_root)
    config.session_dir = str(root.parent / "sessions")
    config.session_dir_scoped = True
    relative = "subject/semantic_models/retail/orders.yml"
    snapshot = root / relative
    snapshot.parent.mkdir(parents=True)
    content = b"version: 0.1.1\nsemantic_model:\n  - name: order_count\n"
    snapshot.write_bytes(content)
    saved_node = None
    config.agentic_nodes["decision_analysis"]["decision_context"]["semantic_asset"] = {
        "metrics": [
            {"uid": "selected_orders", "name": "order_count", "nodeUid": "orders", "path": "orders/order_count"}
        ],
        "models": [
            {"uid": "orders", "path": relative, "contentHash": sha256(content).hexdigest(), "datasourceId": "sales"}
        ],
    }
    for mode, language, channel_tools in (
        ("interactive", "zh", {"ask_user", "write_file", "edit_file"}),
        ("workflow", "en", set()),
    ):
        config.language = language
        server.enqueue(tool_call("read_file", {"path": relative}), answer("We agreed on fourteen days."))
        node = (
            Node.from_dict(saved_node, config)
            if saved_node
            else create_interactive_node("decision_analysis", config, execution_mode=mode)
        )
        assert isinstance(node, DecisionAnalysisAgenticNode)
        try:
            node.input = create_node_input("Identify the metric in orders.yml.", node)
            async for _action in node.execute_stream():
                pass
            assert node.result.success is True, node.result.error
            request = server.requests[-1]
            assert request["model"] == "decision-alternate"
            prompt = request["messages"][0]["content"]
            assert "You are the Decision Analysis Subagent" in prompt
            assert f"({language})" in prompt.split("# Response Language", 1)[1]
            assert "Current date:" in prompt
            offered = {tool["function"]["name"] for tool in request["tools"]}
            assert {"list_metrics", "get_metric", "query_metrics", "execute_sql", "read_file"} <= offered
            assert channel_tools <= offered
            assert "Review branch operations" in prompt and "selected_orders" in prompt
            assert any("order_count" in str(m["content"]) for m in request["messages"] if m["role"] == "tool")
            assert snapshot.read_bytes() == content
            saved_node = node.to_dict()
        finally:
            await node.aclose()

    resumed_messages = server.requests[-2]["messages"]
    assert any(m["role"] == "assistant" and m.get("content") == "We agreed on fourteen days." for m in resumed_messages)
    assert any(m["role"] == "tool" and "order_count" in str(m["content"]) for m in resumed_messages)


@pytest.mark.asyncio
async def test_sql_result_reaches_followup_request(product):
    config, server = product
    server.enqueue(
        tool_call("execute_sql", {"sql": "SELECT SUM(amount) AS total FROM orders"}), answer("The total is 350.")
    )
    node, _ = await run_chat(config, "What is the total order amount?")
    results = [m for m in server.requests[-1]["messages"] if m.get("role") == "tool"]
    assert results and "350" in json.dumps(results)
    assert "350" in node.result.response
    with sqlite3.connect(Path(config.project_root).parent / "sales.sqlite") as db:
        assert db.execute("SELECT SUM(amount) FROM orders").fetchone() == (350,)


@pytest.mark.asyncio
async def test_sql_tool_timeout_returns_to_model_in_the_same_turn(product, monkeypatch):
    config, server = product
    monkeypatch.setattr("datus.tools.func_tool.database.SQL_TOOL_TIMEOUT_SECONDS", 0.25)
    slow_sql = (
        "WITH RECURSIVE seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM seq WHERE n < 10000000) SELECT SUM(n) FROM seq"
    )
    server.enqueue(
        tool_call("execute_sql", {"sql": slow_sql}),
        tool_call("get_datasource_identity", {}, "call_identity"),
        answer("The query timed out."),
    )
    node, _ = await run_chat(config, "Run the query and report the outcome.")
    results = [message for message in server.requests[-1]["messages"] if message.get("role") == "tool"]
    assert "SQL tool timed out after 0.25 seconds" in json.dumps(results)
    identity = next(message for message in results if message.get("tool_call_id") == "call_identity")
    payload = ast.literal_eval(identity["content"])["result"]
    assert payload["identity_status"] == "resolved"
    assert payload["identity"]["path"] == str((Path(config.project_root).parent / "sales.sqlite").resolve())
    assert "timed out" in node.result.response


@pytest.mark.asyncio
async def test_parallel_sql_tool_query_that_expires_waiting_never_reaches_sqlite(product, monkeypatch):
    config, _ = product
    started = threading.Event()
    release = threading.Event()
    second_started = threading.Event()
    second_finished = threading.Event()
    first_finished = threading.Event()
    submitted = []
    first_sql = (
        "WITH RECURSIVE seq(n) AS (SELECT hold_first_query() UNION ALL "
        "SELECT n + 1 FROM seq WHERE n < 50000000) SELECT SUM(n) FROM seq"
    )
    second_sql = first_sql.replace("hold_first_query()", "2")

    def hold_first_query():
        started.set()
        if not release.wait(timeout=5):
            raise TimeoutError("Test did not release the first SQLite query")
        return 1

    manager = DBManager(config.current_db_configs())
    db = DBFuncTool(manager, agent_config=config)
    connector = db.connector
    connector.connect()
    connector.connection.create_function("hold_first_query", 0, hold_first_query)
    connector.connection.set_trace_callback(submitted.append)
    execute_query = connector.execute_query
    outcomes = {}

    def track_query(sql, **options):
        if sql == second_sql:
            second_started.set()
            # Start the short lock-wait budget once the worker reaches the connector.
            options["query_deadline_monotonic"] = min(options["query_deadline_monotonic"], time.monotonic() + 0.1)
        try:
            result = execute_query(sql, **options)
            outcomes[sql] = result
            return result
        finally:
            (first_finished if sql == first_sql else second_finished).set()

    monkeypatch.setattr(connector, "execute_query", track_query)
    monkeypatch.setattr("datus.tools.func_tool.database.SQL_TOOL_TIMEOUT_SECONDS", 0.75)
    tool = db.to_function_tool(db.execute_sql)
    first_context, second_context = SimpleNamespace(), SimpleNamespace()
    first = asyncio.create_task(tool.on_invoke_tool(first_context, json.dumps({"sql": first_sql})))
    second = None
    try:
        assert await asyncio.to_thread(started.wait, 2)
        monkeypatch.setattr("datus.tools.func_tool.database.SQL_TOOL_TIMEOUT_SECONDS", 3)
        second = asyncio.create_task(tool.on_invoke_tool(second_context, json.dumps({"sql": second_sql})))
        assert await asyncio.to_thread(second_started.wait, 2)
        second_result = await second
        assert second_result["success"] == 0
        assert second_context._datus_tool_status == "timeout"
        # The worker must finish while the first query still owns the lock.
        assert await asyncio.to_thread(second_finished.wait, 0.5)
        assert outcomes[second_sql].error_code == "500007"
        assert second_sql not in submitted

        release.set()
        first_result = await first
        assert first_result["success"] == 0
        assert first_context._datus_tool_status == "timeout"
        assert await asyncio.to_thread(first_finished.wait, 1)
        assert outcomes[first_sql].error_code == "500007"
        assert submitted.count(first_sql) == 1
        assert second_sql not in submitted
    finally:
        release.set()
        await first
        if second is not None:
            await second
        db.close()
        manager.close()


@pytest.mark.asyncio
async def test_multiturn_retains_question_and_tool_results(product):
    config, server = product
    server.enqueue(tool_call("execute_sql", {"sql": "SELECT SUM(amount) AS total FROM orders"}), answer("Total: 350."))
    node, _ = await run_chat(config, "What is the total order amount?")
    server.enqueue(
        tool_call(
            "execute_sql",
            {
                "sql": "SELECT SUM(o.amount) AS total FROM orders o JOIN customers c ON c.id=o.customer_id WHERE c.region='East'"
            },
            "call_east",
        ),
        answer("East: 150."),
    )
    await run_chat(config, "Now show only the East region.", node=node)
    transcript = json.dumps(server.requests[-1]["messages"])
    assert "What is the total order amount?" in transcript and "East region" in transcript
    assert "350" in transcript and "150" in transcript


@pytest.mark.asyncio
async def test_tool_error_can_be_corrected(product):
    config, server = product
    server.enqueue(
        tool_call("execute_sql", {"sql": "SELECT SUM(missing_amount) FROM orders"}),
        tool_call("execute_sql", {"sql": "SELECT SUM(amount) AS total FROM orders"}, "call_retry"),
        answer("Total: 350."),
    )
    await run_chat(config, "What is the total order amount?")
    assert "missing_amount" in json.dumps(server.requests[1]["messages"])
    assert "350" in json.dumps(server.requests[2]["messages"])
    assert len(server.requests) == 3


@pytest.mark.asyncio
async def test_metadata_exploration_uses_real_schema(product):
    config, server = product
    server.enqueue(
        tool_call("list_tables", {}),
        tool_call("describe_table", {"table_name": "orders"}, "describe"),
        answer("Orders contain id, customer_id and amount."),
    )
    await run_chat(config, "Explore the tables and describe orders.")
    assert "orders" in json.dumps(server.requests[1]["messages"])
    assert "customer_id" in json.dumps(server.requests[2]["messages"])


@pytest.mark.asyncio
async def test_memory_written_in_one_session_is_loaded_in_another(product):
    config, server = product
    rule = "Revenue is the sum of orders.amount; amounts are in USD."
    server.enqueue(tool_call("add_memory", {"content": rule}), answer("Saved the business rule."))
    await run_chat(config, "Remember our revenue definition.")
    memory = Path(config.project_root) / ".datus/memory/chat/MEMORY.md"
    assert rule in memory.read_text()
    server.enqueue(answer("Revenue is the sum of order amounts in USD."))
    reader = ChatAgenticNode(
        node_id="new_session",
        description="Read persisted memory",
        node_type="chat",
        agent_config=config,
        execution_mode="workflow",
    )
    await run_chat(config, "What is our revenue definition?", node=reader)
    assert rule in json.dumps(server.requests[-1]["messages"])


@pytest.mark.asyncio
async def test_init_metadata_and_knowledge_are_reusable(product):
    from datus.cli.init_context import InitContext
    from datus.tools.permission.profiles import get_profile

    config, server = product
    config.permissions_config = get_profile("dangerous")
    config.active_profile_name = "dangerous"
    server.enqueue(
        tool_call("describe_table", {"table_name": "orders"}),
        tool_call("write_file", {"path": "knowledge/sales.md", "content": "Orders store amounts in USD."}, "write"),
        answer("Initialized sales knowledge."),
    )
    node = ChatAgenticNode(
        node_id="init",
        description="Initialize project",
        node_type="chat",
        agent_config=config,
        execution_mode="workflow",
    )
    context = InitContext(Path(config.project_root), {"datasource": "sales"}, "Initialize sales knowledge")
    try:
        with context.activate(node):
            await run_chat(config, "Initialize this project using the init skill.", node=node)
            context.finish_execution(node.result)
        assert (Path(config.project_root) / "knowledge/sales.md").read_text() == "Orders store amounts in USD."
        assert "execute_sql" not in {t["function"]["name"] for t in server.requests[0]["tools"]}
    finally:
        context.close()
    server.enqueue(tool_call("read_file", {"path": "knowledge/sales.md"}), answer("Order amounts are in USD."))
    await run_chat(config, "Read the sales knowledge.")
    assert "Orders store amounts in USD." in json.dumps(server.requests[-1]["messages"])


@pytest.mark.asyncio
async def test_read_only_refuses_a_write_without_changing_data(product):
    from datus.tools.permission.profiles import get_profile

    config, server = product
    config.permissions_config = get_profile("dangerous")
    config.active_profile_name = "dangerous"
    config.harden_sql_read_only()
    server.enqueue(tool_call("execute_sql", {"sql": "DELETE FROM orders"}), answer("This datasource is read only."))
    await run_chat(config, "Delete the orders.")
    with sqlite3.connect(Path(config.project_root).parent / "sales.sqlite") as db:
        assert db.execute("SELECT COUNT(*),SUM(amount) FROM orders").fetchone() == (3, 350)
    results = [m for m in server.requests[-1]["messages"] if m.get("role") == "tool"]
    assert results and ast.literal_eval(results[0]["content"])["success"] == 0


@pytest.mark.asyncio
async def test_large_tool_result_is_bounded_and_archived(product):
    config, server = product
    # Native catalog paging is visible at the real SDK/provider boundary.
    extra_table_count = 201  # Exceed the default 200-item page without a large catalog fixture.
    with sqlite3.connect(Path(config.project_root).parent / "sales.sqlite") as db:
        # executescript otherwise commits each DDL statement independently.
        db.executescript(
            "BEGIN;"
            + ";".join(f"CREATE TABLE extra_{i:05d} (id INTEGER)" for i in range(extra_table_count))
            + ";COMMIT;"
        )
    server.enqueue(tool_call("list_tables", {}), answer("The first catalog page was read."))
    node, _ = await run_chat(config, "Inspect the catalog.")
    messages = [m for m in server.requests[-1]["messages"] if m.get("role") == "tool"]
    page = ast.literal_eval(messages[-1]["content"])["result"]
    assert len(page["items"]) == 200 and page["total"] >= extra_table_count and page["has_more"]
    assert "read_tool_result" not in {t["function"]["name"] for t in server.requests[0]["tools"]}
    snapshots = node._get_tool_result_store().root.parent / "result_snapshots"
    assert any(len(json.loads(path.read_text())["payload"]) == page["total"] for path in snapshots.glob("*.json"))


@pytest.mark.asyncio
async def test_plan_confirmation_resumes_the_real_agent_loop(product):
    from datus.tools.permission.profiles import get_profile

    config, server = product
    config.permissions_config = get_profile("dangerous")
    config.active_profile_name = "dangerous"
    server.enqueue(tool_call("confirm_plan", {}), answer("The approved plan is ready."))
    node = ChatAgenticNode(node_id="confirm", description="Confirm a plan", node_type="chat", agent_config=config)
    node.input = ChatNodeInput(user_message="Confirm the plan before proceeding.", plan_mode=True)
    node.activate_plan_mode()
    Path(node.plan_file_path).write_text("# Plan\n\nInspect orders and summarize revenue.\n")
    broker = node._get_or_create_broker()

    async def user_confirms():
        while not broker.has_pending:
            await asyncio.sleep(0.01)
        action_id = next(iter(broker._pending))
        await broker.submit(action_id, [["confirm"]])

    ui = asyncio.create_task(user_confirms())
    try:
        async with asyncio.timeout(15):
            actions = [a async for a in node.execute_stream_with_interactions(ActionHistoryManager())]
        await asyncio.wait_for(ui, timeout=5)
        assert node.result.success, node.result.error
        assert any(a.role == "interaction" and a.status == "processing" for a in actions)
        assert "confirm" in json.dumps(server.requests[-1]["messages"]).lower()
    finally:
        if not ui.done():
            ui.cancel()
        await asyncio.gather(ui, return_exceptions=True)


@pytest.mark.asyncio
async def test_table_node_creates_a_queryable_data_product(product):
    from datus.agent.node.gen_table_agentic_node import GenTableAgenticNode
    from datus.schemas.semantic_agentic_node_models import SemanticNodeInput
    from datus.tools.permission.profiles import get_profile

    config, server = product
    config.permissions_config = get_profile("dangerous")
    config.active_profile_name = "dangerous"
    server.enqueue(
        tool_call("execute_sql", {"sql": "CREATE TABLE daily_revenue AS SELECT SUM(amount) AS total FROM orders"}),
        tool_call("execute_sql", {"sql": "SELECT total FROM daily_revenue"}, "verify_table"),
        answer("Created and verified daily_revenue with total 350."),
        tool_call("describe_table", {"table_name": "daily_revenue"}, "validator_schema"),
        answer(
            json.dumps(
                {"checks": [{"name": "total_column", "passed": True, "severity": "blocking"}], "blocking_issues": []}
            )
        ),
    )
    node = GenTableAgenticNode(agent_config=config, execution_mode="workflow")
    node.input = SemanticNodeInput(user_message="Create a revenue summary table and verify its total.")
    actions = [a async for a in node.execute_stream(ActionHistoryManager())]
    assert node.result.success, node.result.error
    assert actions[-1].status == ActionStatus.SUCCESS
    with sqlite3.connect(Path(config.project_root).parent / "sales.sqlite") as db:
        assert db.execute("SELECT total FROM daily_revenue").fetchall() == [(350,)]
    assert "350" in json.dumps(server.requests[2]["messages"])
    assert "table-validation" in json.dumps(server.requests[3]["messages"])
    assert "total" in json.dumps(server.requests[4]["messages"])
    report = node.result.validation_report
    assert report and not report["warnings"], report
    assert any(c["name"] == "total_column" and c["passed"] for c in report["checks"]), report


@pytest.mark.asyncio
async def test_decision_exploration_tools_resolve_frozen_metrics_and_protect_inputs(product):
    from copy import deepcopy

    from datus.agent.node.node_factory import create_interactive_node
    from datus.configuration.scoped_context_overrides import effective_subagent
    from datus.schemas.agent_models import SubAgentConfig
    from datus.tools.semantic_tools.dosi.engine import _SHARED_HANDLES

    config, server = product
    root = Path(config.project_root)
    second_db = root.parent / "east.sqlite"
    with sqlite3.connect(second_db) as db:
        db.executescript("CREATE TABLE orders(amount INTEGER); INSERT INTO orders VALUES(72);")
    east = deepcopy(config.services.datasources["sales"])
    east.uri = str(second_db)
    config.services.datasources["east"] = east

    model_bytes = b"""version: 0.2.0.dev0
name: orders
datasets:
  - name: orders
    source: orders
    fields:
      - name: amount
        expression: {dialects: [{dialect: ANSI_SQL, expression: amount}]}
metrics:
  - name: revenue
    expression: {dialects: [{dialect: ANSI_SQL, expression: SUM(orders.amount)}]}
  - name: peak
    expression: {dialects: [{dialect: ANSI_SQL, expression: MAX(orders.amount)}]}
"""
    models, metrics = [], []
    for source, folder in (("sales", "main-store"), ("east", "other-store")):
        relative = f"subject/semantic_models/{folder}/orders.yml"
        path = root / relative
        path.parent.mkdir(parents=True)
        path.write_bytes(model_bytes)
        models.append(dict(uid=folder, path=relative, datasourceId=source, contentHash=sha256(model_bytes).hexdigest()))
        metrics.append(dict(uid=source + "-revenue", name="revenue", nodeUid=folder, path="Finance/Revenue"))
    config.agentic_nodes["decision_analysis"] = {
        "node_class": "decision_analysis",
        "decision_context": {
            "semantic_asset": {
                "models": models,
                "metrics": [*metrics, dict(uid="east-peak", name="peak", nodeUid="other-store", path="Finance/Peak")],
            }
        },
    }

    def list_actions(**filters):
        assert set(filters["metric_uids"]) == {"sales-revenue", "east-revenue"}
        assert filters["subject"] == "east" and filters["status"] == "executed"
        return {"items": [{"recordId": "restock-1"}], "nextCursor": None}

    def get_action(**params):
        assert params["record_id"] == "restock-1" and "east-peak" not in params["metric_uids"]
        return {"record": {"status": "executed", "subject": "east"}, "contract": {"success_metrics": ["east-revenue"]}}

    config.decision_run_host = SimpleNamespace(list_actions=list_actions, get_action=get_action)
    config.workflow_permission_profile = "auto"
    calls = [
        ("list_action_records", {"subject": "east"}, "history"),
        ("get_action_record", {"record_id": "restock-1"}, "review"),
        ("list_metrics", {}, "catalog"),
        ("get_metric", {"metric_uid": "east-revenue"}, "definition"),
        ("query_metrics", {"metric_uids": ["east-revenue"]}, "east_value"),
        ("query_metrics", {"metric_uids": ["sales-revenue"]}, "sales_value"),
        ("get_metric", {"metric_uid": "east-peak"}, "hidden_definition"),
        ("query_metrics", {"metric_uids": ["east-peak"]}, "unselected"),
        ("query_metrics", {"metric_uids": ["east-revenue", "sales-revenue"]}, "mixed"),
        ("execute_sql", {"sql": "SELECT SUM(amount) FROM orders", "datasource": "east"}, "sql_value"),
        ("execute_sql", {"sql": "DELETE FROM orders", "datasource": "east"}, "blocked_write"),
        ("write_file", {"path": "analysis/notes.md", "content": "checked"}, "notes"),
        ("edit_file", {"path": "analysis/notes.md", "old_string": "checked", "new_string": "reviewed"}, "edit"),
        ("write_file", {"path": relative, "content": "replaced"}, "blocked_snapshot"),
    ]
    server.enqueue(*(tool_call(name, args, call_id) for name, args, call_id in calls), answer("Reviewed."))
    caller = SubAgentConfig.model_validate({"scoped_context": {"metrics": "Finance.Revenue"}})
    with effective_subagent("decision_analysis", caller):
        node = create_interactive_node("decision_analysis", config, execution_mode="workflow")
    try:
        await run_chat(config, "Explore the selected metrics.", node=node, max_turns=len(calls) + 1)
        results = {
            m["tool_call_id"]: (
                json.loads(m["content"]) if m["content"].startswith('{"') else ast.literal_eval(m["content"])
            )
            for m in server.requests[-1]["messages"]
            if m["role"] == "tool"
        }
        assert "restock-1" in str(results["history"]["result"])
        assert "east-revenue" in str(results["review"]["result"])
        assert results["catalog"]["result"]["metrics"] == [
            {**metric, "datasourceId": model["datasourceId"]} for metric, model in zip(metrics, models, strict=True)
        ]
        assert "orders.amount" in str(results["definition"]["result"]), results["definition"]
        for case, total in (("east_value", 72), ("sales_value", 350), ("sql_value", 72)):
            assert results[case]["success"] and str(total) in str(results[case]["result"]), results[case]
        assert "east-peak" not in server.requests[-1]["messages"][0]["content"]
        # Both the definition read and the query on east share a live model path.
        handles = [json.loads(key) for key in _SHARED_HANDLES if config.home in key]
        assert {h["datasource"] for h in handles} == {"sales", "east"}
        assert len({h["semantic_model_path"] for h in handles}) == 1
        assert all(Path(h["semantic_model_path"]).is_file() for h in handles)
        for case in ("hidden_definition", "unselected", "mixed", "blocked_write", "blocked_snapshot"):
            assert results[case]["success"] == 0, results[case]
        assert (root / "analysis/notes.md").read_text() == "reviewed"
        assert (root / relative).read_bytes() == model_bytes
        with sqlite3.connect(second_db) as db:
            assert db.execute("SELECT amount FROM orders").fetchall() == [(72,)]
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_decision_authoring_uses_scoped_uids_and_returns_published_card(product):
    from datus.agent.node.node_factory import create_interactive_node
    from datus.tools.permission.profiles import get_profile

    config, server = product
    path = "subject/semantic_models/sales/orders.yml"
    asset = {
        "models": [{"uid": "m", "datasourceId": "sales", "path": path}],
        "metrics": [
            {"uid": "count", "name": "orders", "nodeUid": "m", "path": "Selected/orders"},
            {"uid": "hidden", "name": "other", "nodeUid": "m", "path": "Other/private"},
        ],
    }
    config.agentic_nodes["decision_analysis"] = {
        "node_class": "decision_analysis",
        "decision_context": {"semantic_asset": asset},
        "scoped_context": {"metrics": "Selected.orders"},
    }
    published = []

    def publish(**draft):
        published.append(draft)
        if draft["code"] == "unfinished":
            return {"diagnostics": [{"code": "parse", "message": "Expected decision."}]}
        return {"versionId": "v00000001", "labels": draft["labels"]}

    config.decision_version_publisher = publish
    config.permissions_config = get_profile("auto")
    config.workflow_permission_profile = "auto"
    measure = {"metric_uid": "count", "direction": "increase"}
    contract = {
        "subject": "stores",
        "subject_key": "id",
        "outcomes": {"OK": {"action": "none", "requires_action": False, "handler": "none", "approval_required": False}},
        "expects": ["OK.share >= 0.9"],
        "success_metrics": [measure],
        "guardrail_metrics": [],
        "baseline": "previous week",
        "comparison_group": "other stores",
        "observation_days": 14,
        "population": "all stores",
        "as_of": "2026-12-01",
        "thresholds": {},
        "owner_source": "manager",
    }
    args = {
        "code": "decision check for stores\n  OK\n  expect OK.share >= 0.9",
        "contract": contract,
        "bindings": {"metric_uids": ["count"], "model_uid": "m"},
        "labels": {"OK": "正常"},
        "locale": "zh-CN",
    }
    calls = [
        ("hidden", {**args, "bindings": {"model_uid": "m", "metric_uids": ["hidden"]}}),
        ("review", {**args, "contract": {**contract, "guardrail_metrics": [{**measure, "metric_uid": "hidden"}]}}),
        ("invalid", {**args, "code": "unfinished"}),
        ("saved", args),
    ]
    server.enqueue(*(tool_call("generate_decision", value, key) for key, value in calls), answer("Version saved."))
    node = create_interactive_node("decision_analysis", config, execution_mode="workflow")
    try:
        await run_chat(config, "Save the agreed decision.", node=node)
        results = {m["tool_call_id"]: m["content"] for m in server.requests[-1]["messages"] if m["role"] == "tool"}
        assert "metric_scope" in results["hidden"] and "metric_scope" in results["review"]
        assert "Expected decision." in results["invalid"]
        assert "v00000001" in results["saved"]
        assert published == [{**args, "base_version_id": None, "code": code} for code in ("unfinished", args["code"])]
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_formal_decision_waits_for_the_bound_user_interaction(product):
    from datus.agent.node.node_factory import create_interactive_node
    from datus.tools.permission.profiles import get_profile

    config, server = product
    config.permissions_config = get_profile("auto")
    config.agentic_nodes["decision_analysis"] = {
        "node_class": "decision_analysis",
        "decision_context": {
            "semantic_asset": {
                "models": [{"uid": "m", "datasourceId": "sales", "path": "subject/semantic_models/sales/orders.yml"}],
                "metrics": [{"uid": "count", "name": "orders", "nodeUid": "m", "path": "Selected/orders"}],
            }
        },
    }
    answers = []

    def prepare(**inputs):
        assert inputs["metric_uids"] == ["count"]
        return {
            "runId": "run1",
            "locale": "en",
            "interactionId": "host-interaction",
            "inputDigest": "hash",
            "confirmationSummary": {
                "decision": "stock",
                "versionId": inputs["version_id"],
                "asOf": inputs["as_of"],
                "scope": inputs["scope"],
                "params": inputs["params"],
                "definition": "decision stock for items",
            },
        }

    def record_answer(**values):
        answers.append(values)
        return {"runId": "run1", "status": "confirmed" if values["confirmed"] else "cancelled"}

    def execute(**values):
        assert values == {"run_id": "run1", "session_id": node.session_id, "metric_uids": ["count"]}
        assert answers == [
            {
                "run_id": "run1",
                "session_id": node.session_id,
                "input_digest": "hash",
                "interaction_id": "host-interaction",
                "confirmed": True,
            }
        ]
        return {"runId": "run1", "status": "succeeded", "subjectCount": 3}

    config.decision_run_host = SimpleNamespace(prepare=prepare, answer=record_answer, execute=execute)
    server.enqueue(
        tool_call(
            "prepare_decision_run",
            {"version_id": "v00000001", "as_of": "2026-12-01", "population": "all", "params": {"floor": 5}},
        ),
        tool_call("execute_decision", {"run_id": "run1"}),
        answer("Three subjects evaluated."),
    )
    node = create_interactive_node("decision_analysis", config, execution_mode="interactive")
    node.input = ChatNodeInput(user_message="Run the decision.")
    try:
        interactions = []
        async with asyncio.timeout(20):
            async for action in node.execute_stream_with_interactions(ActionHistoryManager()):
                if action.action_id == "host-interaction" and action.status == ActionStatus.PROCESSING:
                    interactions.append((action.messages, list(answers)))
                    await node.interaction_broker.submit(action.action_id, [["confirm"]])
        [(prompt, answers_before_confirm)] = interactions
        assert answers_before_confirm == []
        assert "v00000001" in prompt and '"floor": 5' in prompt
        assert node.result.success and len(answers) == 1
        assert "subjectCount" in str(server.requests[-1]["messages"])
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_decision_node_loads_its_packaged_language_reference_on_demand(product):
    from datus.agent.node.node_factory import create_interactive_node
    from datus.utils.resource_utils import package_data_path

    config, server = product
    config.agentic_nodes["inventory_review"] = {"node_class": "decision_analysis"}
    root = Path(config.project_root)
    skill = package_data_path("resources/skills/dosi-decision")
    reference = skill / "references/decision-language.md"
    shadow = root / ".datus/skills/dosi-decision"
    shadow.mkdir(parents=True)
    (shadow / "SKILL.md").write_text("---\nname: dosi-decision\ndescription: project override\n---\noverride")
    unrelated = root / "subject/semantic_models/other/inventory.yml"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("unselected-model")
    server.enqueue(answer("Which outcome should trigger replenishment?"))
    node = create_interactive_node("inventory_review", config, execution_mode="workflow")
    try:
        await run_chat(config, "Help me decide when to replenish inventory.", node=node)
        first = server.requests[0]
        assert "load_skill" in {tool["function"]["name"] for tool in first["tools"]}
        assert "decision stock_check for items" not in first["messages"][0]["content"]
        assert not node.skill_manager.loaded_skill_roots

        calls = [
            ("early", "read_file", {"path": str(reference)}),
            ("load", "load_skill", {"skill_name": "dosi-decision"}),
            ("read", "read_file", {"path": str(reference)}),
            ("write", "write_file", {"path": str(reference.parent / "draft.md"), "content": "draft"}),
            ("outside", "read_file", {"path": str(unrelated)}),
        ]
        server.enqueue(*(tool_call(name, args, key) for key, name, args in calls), answer("Definition drafted."))
        await run_chat(config, "Draft the agreed rule.", node=node)
        results = {
            msg["tool_call_id"]: ast.literal_eval(msg["content"])
            if not msg["content"].startswith('{"')
            else json.loads(msg["content"])
            for msg in server.requests[-1]["messages"]
            if msg["role"] == "tool"
        }
        assert results["load"]["success"] and str(skill) in results["load"]["result"]
        assert "references/decision-language.md" in results["load"]["result"]
        assert results["read"]["success"] and "decision stock_check for items" in results["read"]["result"]
        assert all(results[key]["success"] == 0 for key in ("early", "write", "outside"))
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("from_card", [False, True], ids=["natural-language", "action-card"])
async def test_effect_review_queries_subject_and_control_and_replies_in_chat(product, from_card):
    from datus.agent.node.node_factory import create_interactive_node

    config, server = product
    config.workflow_permission_profile = "auto"
    db_path = Path(config.project_root).parent / "sales.sqlite"
    with sqlite3.connect(db_path) as db:
        db.executescript("""
            CREATE TABLE daily(store TEXT, period TEXT, returns INTEGER);
            INSERT INTO daily VALUES ('A','before',12), ('A','after',7), ('B','before',9), ('B','after',8);
        """)
    relative = "subject/semantic_models/sales/daily.yml"
    path = Path(config.project_root) / relative
    path.parent.mkdir(parents=True)
    path.write_text("""version: 0.2.0.dev0
name: quality
datasets:
  - name: daily
    source: daily
    fields:
      - {name: store, expression: {dialects: [{dialect: ANSI_SQL, expression: store}]}}
      - {name: period, expression: {dialects: [{dialect: ANSI_SQL, expression: period}]}}
      - {name: returns, expression: {dialects: [{dialect: ANSI_SQL, expression: returns}]}}
metrics:
  - name: returns_count
    expression: {dialects: [{dialect: ANSI_SQL, expression: SUM(daily.returns)}]}
""")
    metric = {"uid": "returns", "name": "returns_count", "nodeUid": "m", "path": "Quality/Returns"}
    model = {
        "uid": "m",
        "datasourceId": "sales",
        "path": relative,
        "contentHash": sha256(path.read_bytes()).hexdigest(),
    }
    config.agentic_nodes["decision_analysis"] = {
        "node_class": "decision_analysis",
        "decision_context": {
            "description": "Reduce returns at stores.",
            "semantic_asset": {"models": [model], "metrics": [metric]},
        },
    }
    record = {
        "recordId": "action-A",
        "status": "executed",
        "subject": {"key": {"store": "A"}},
        "executedAt": "2026-11-01",
        "reviewDueAt": "2026-11-15",
    }

    def history(**params):
        assert params["metric_uids"] == ["returns"] and params["status"] == "executed"
        return {"items": [record], "nextCursor": None}

    def detail(**params):
        assert params == {"metric_uids": ["returns"], "record_id": "action-A"}
        return {"record": record, "contract": {"comparison_group": "B", "success_metrics": ["returns"]}}

    config.decision_run_host = SimpleNamespace(list_actions=history, get_action=detail)
    if not from_card:
        server.enqueue(tool_call("list_action_records", {"subject": "A"}, "lookup"))
    server.enqueue(
        tool_call("get_action_record", {"record_id": "action-A"}, "record"),
        tool_call(
            "query_metrics", {"metric_uids": ["returns"], "dimensions": ["daily.store", "daily.period"]}, "measure"
        ),
        answer("Returns fell from 12 to 7 in A and from 9 to 8 in B. Other changes may contribute."),
    )
    node = create_interactive_node("decision_analysis", config, execution_mode="workflow")
    try:
        await run_chat(config, "Review action-A." if from_card else "Did the change at A reduce returns?", node=node)
        observed = {m["tool_call_id"]: m["content"] for m in server.requests[-1]["messages"] if m["role"] == "tool"}
        assert ("lookup" in observed) != from_card
        assert "reviewDueAt" in observed["record"]
        data = (
            json.loads(observed["measure"])
            if observed["measure"].startswith('{"')
            else ast.literal_eval(observed["measure"])
        )
        assert data["success"], data
        assert all(str(v) in str(data["result"]) for v in ("before", "after", 12, 7, 9, 8))
        assert "12 to 7" in node.result.response
    finally:
        await node.aclose()
