"""A01: a continuing authoring session must follow the selected datasource."""

import csv
import io
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode
from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus
from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeInput
from datus.schemas.semantic_agentic_node_models import SemanticNodeInput
from datus.storage.metric.store import MetricRAG
from datus.storage.reference_template.store import ReferenceTemplateRAG
from datus.tools.func_tool.context_search import ContextSearchTools
from datus.tools.func_tool.semantic_tools import SemanticTools
from datus.tools.registry.subagent_policy import tool_reference
from datus.utils.exceptions import DatusException
from datus.utils.path_manager import reset_path_manager
from tests.helpers.product_acceptance import ModelServer, answer, isolated_connectors, product_config, tool_call
from tests.integration.agent.test_semantic_modeling_agentic import (
    _call,
    _catalog_names,
    _metric_value,
    _orders_dataset,
    _revenue_metric,
    _use_deterministic_embeddings,
    restore_storage_defaults,  # noqa: F401 - shared storage lifecycle fixture
)

pytestmark = [pytest.mark.acceptance, pytest.mark.timeout(60), pytest.mark.usefixtures("restore_storage_defaults")]


def _revenue(node, **arguments):
    return _metric_value(node, "revenue", **arguments)


@pytest.mark.asyncio
async def test_same_session_switches_source_before_querying_and_authoring_metrics(tmp_path, monkeypatch):
    """Same table names cannot hide a stale DB tool or semantic write scope."""
    reset_path_manager()
    _use_deterministic_embeddings(monkeypatch)
    sources = {}
    for name, amount in (("source_a", 111), ("source_b", 777)):
        database = tmp_path / f"{name}.sqlite"
        with sqlite3.connect(database) as db:
            db.executescript(
                "CREATE TABLE orders(order_id INTEGER PRIMARY KEY,region TEXT,amount REAL);"
                f"INSERT INTO orders VALUES(1,'east',{amount});"
            )
        sources[name] = {"type": "sqlite", "uri": str(database), "default": name == "source_a"}

    try:
        with isolated_connectors(), ModelServer().running() as server:
            config = product_config(tmp_path, server.url, datasources=sources)
            config.current_datasource = "source_a"
            monkeypatch.chdir(config.project_root)
            node = SemanticModelingAgenticNode(agent_config=config, execution_mode="workflow")
            query = "SELECT SUM(amount) AS total FROM orders"
            server.enqueue(
                tool_call("execute_sql", {"sql": query, "datasource": "source_a"}),
                tool_call(
                    "submit_semantic_delivery",
                    {"status": "skipped", "skip_reason": "no_semantic_change", "output": "A:111"},
                    "delivery_a",
                ),
                answer("A:111"),
            )
            node.input = SemanticNodeInput(user_message="Read source A total; do not change any semantic assets.")
            first = [a async for a in node.execute_stream(ActionHistoryManager())]
            assert node.result.success is True, node.result.error
            assert first[-1].status == ActionStatus.SUCCESS
            first_queries = [
                a
                for a in first
                if a.role == ActionRole.TOOL and a.action_type == "execute_sql" and a.status == ActionStatus.SUCCESS
            ]
            assert len(first_queries) == 1
            first_output = first_queries[0].output["raw_output"]
            assert first_output["success"] == 1
            assert first_output["execution_context"]["datasource"] == "source_a"
            first_rows = list(csv.DictReader(io.StringIO(first_output["result"]["compressed_data"])))
            assert len(first_rows) == 1
            assert float(first_rows[0]["total"]) == 111
            session_id = node.session_id
            assert session_id
            first_request_count = len(server.requests)

            # Exercise the production slash-command switch and tool refresh while
            # supplying only the CLI shell, not an interactive terminal.
            from datus.cli.chat_commands import ChatCommands
            from datus.cli.cli_context import CliContext
            from datus.cli.datasource_commands import DatasourceCommands
            from datus.cli.repl import DatusCLI

            cli = SimpleNamespace(
                agent_config=config,
                console=Console(file=io.StringIO()),
                db_manager=node.db_func_tool._db_manager,
                cli_context=CliContext(),
                at_completer=None,
            )
            chat = SimpleNamespace(current_node=node, cli=cli)
            chat.update_chat_node_tools = lambda: ChatCommands.update_chat_node_tools(chat)
            cli.chat_commands = chat
            cli.reset_session = lambda: DatusCLI.reset_session(cli)
            DatasourceCommands(cli).cmd("source_b")
            assert config.current_datasource == "source_b"
            assert node.db_func_tool._default_datasource == "source_b"
            target = "subject/semantic_models/source_b/switched_orders.yml"
            server.enqueue(
                tool_call("execute_sql", {"sql": query}, "query_b"),
                tool_call(
                    "upsert_osi_datasets",
                    {"path": target, "datasets_json": [_orders_dataset()], "create_model_name": "switched_orders"},
                    "dataset_b",
                ),
                tool_call("upsert_osi_metrics", {"path": target, "metrics_json": [_revenue_metric()]}, "metric_b"),
                tool_call(
                    "submit_semantic_delivery",
                    {"status": "generated", "output": "B total:777; saved its revenue metric."},
                    "delivery_b",
                ),
                answer("B total:777; saved its revenue metric."),
            )
            node.input = SemanticNodeInput(
                user_message="Now use source B, read its total and create its revenue metric."
            )
            second = [a async for a in node.execute_stream(ActionHistoryManager())]
            assert node.session_id == session_id
            assert node.result.success is True, node.result.error
            assert second[-1].status == ActionStatus.SUCCESS
            assert node.result.status == "generated"
            calls = [a for a in second if a.role == ActionRole.TOOL and a.status == ActionStatus.SUCCESS]
            sql_calls = [a for a in calls if a.action_type == "execute_sql"]
            assert len(sql_calls) == 1
            sql_arguments = sql_calls[0].input["arguments"]
            if isinstance(sql_arguments, str):
                sql_arguments = json.loads(sql_arguments)
            assert sql_arguments["sql"] == query
            assert "datasource" not in sql_arguments  # The selected source must supply the default.
            sql_output = sql_calls[0].output["raw_output"]
            assert sql_output["success"] == 1
            assert sql_output["execution_context"]["datasource"] == "source_b"
            query_rows = list(csv.DictReader(io.StringIO(sql_output["result"]["compressed_data"])))
            assert len(query_rows) == 1
            assert float(query_rows[0]["total"]) == 777
            assert {"upsert_osi_datasets", "upsert_osi_metrics"} <= {a.action_type for a in calls}
            assert len(server.requests) > first_request_count
            transcript = json.dumps(server.requests[-1]["messages"])
            assert "Read source A total" in transcript
            assert "Now use source B" in transcript

            assert node.result.semantic_models == [target]
            assert (Path(config.project_root) / target).is_file()
            assert not list(config.path_manager.semantic_model_path("source_a").glob("*.yml"))
            for arguments in ({}, {"datasource": "source_b"}):
                catalog = _call(node, "list_metrics", **arguments)
                assert catalog.success == 1, catalog.error
                assert _catalog_names(catalog.result) == {"revenue"}
                assert _revenue(node, **arguments) == 777
            detail = _call(node, "get_metric", name="revenue", datasource="source_b")
            assert detail.success == 1, detail.error
            assert "orders" in detail.result
            assert MetricRAG(config, datasource_id="source_a").get_metrics_size() == 0

            # A fresh Chat turn on A can explicitly read B without changing its default.
            DatasourceCommands(cli).cmd("source_a")
            assert config.current_datasource == "source_a"
            subjects = ContextSearchTools(config, sub_agent_name="chat")
            assert {"list_subject_tree", "search_metrics"} <= {tool.name for tool in subjects.available_tools()}
            tree = subjects.list_subject_tree(datasource="source_b")
            assert tree.success == 1, tree.error
            assert tree.result["sales"]["orders"]["metrics"] == ["revenue"]
            assert subjects.list_subject_tree().result == {}

            chat_metrics = SemanticTools(
                config,
                sub_agent_name="chat",
                tool_groups=("query",),
                enforce_metric_scope=True,
                initialize_runtime=False,
            )
            assert _revenue(SimpleNamespace(semantic_tools=chat_metrics), datasource="source_b") == 777
            assert config.current_datasource == "source_a"

            from datus.tools.func_tool.fs_path_policy import PathZone
            from datus.tools.func_tool.semantic_model_filesystem_tools import SemanticModelFilesystemTools

            scratch = tmp_path / "semantic_scratch"
            scratch.mkdir()
            reference = scratch / "input.yml"
            reference.write_text("name: orders")
            files = SemanticModelFilesystemTools(
                root_path=str(config.path_manager.project_root), session_tmp_dir=scratch, strict=True
            )
            resolved = files.workspace.resolve_path(str(reference))
            assert resolved.zone == PathZone.SESSION_TMP and resolved.read_only is True
            refused = files.edit_file(str(reference), "orders", "rewritten")
            assert refused.success == 0 and "Read-only" in refused.error
            assert files.read_file(str(reference)).result == "name: orders"
    finally:
        reset_path_manager()


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [None, "semantic_tools.*,context_search_tools.*"])
async def test_ask_metrics_single_source_request(tmp_path, monkeypatch, tools):
    """A physical database name must never become a model-selectable connection."""
    reset_path_manager()
    _use_deterministic_embeddings(monkeypatch)
    try:
        with isolated_connectors(), ModelServer().running() as server:
            config = product_config(tmp_path, server.url)
            monkeypatch.chdir(config.project_root)
            config.current_datasource = "sales"
            config.set_runtime_db_context(datasource="sales", database="orders_db", catalog="primary")
            if tools:
                config.agentic_nodes["ask_metrics"] = {
                    "tools": tools,
                    "scoped_context": {
                        "subjects_by_datasource": {"sales": [], "unbound": []},
                        "legacy_subjects_by_datasource": {"sales": ""},
                    },
                }
            reader = AskMetricsAgenticNode(
                node_id="reader",
                node_type="ask_metrics",
                description="Read sales",
                node_name="ask_metrics",
                agent_config=config,
                execution_mode="workflow",
            )
            server.enqueue(answer("No matching metric."))
            reader.input = AskMetricsNodeInput(user_message="How much did we sell?", database="orders_db")
            async for _ in reader.execute_stream(ActionHistoryManager()):
                pass
            assert reader.result.success is True, reader.result.error
            request = server.requests[0]
            user = str(next(m["content"] for m in request["messages"] if m["role"] == "user"))
            assert "Current datasource: sales" in user and "database: orders_db" in user and "catalog: primary" in user
            schemas = {t["function"]["name"]: t["function"]["parameters"] for t in request["tools"]}
            for name in (
                "search_metrics",
                "get_metric",
                "get_dataset",
                "list_metrics",
                "query_metrics",
                "attribute_metrics",
                "attribute_dimensions",
            ):
                assert "datasource" not in schemas[name]["properties"]
                assert "datasource" not in schemas[name].get("required", [])
            metric = next(t for t in reader.tools if t.name == "get_metric")
            forged = await metric.on_invoke_tool(None, json.dumps({"name": "revenue", "datasource": "orders_db"}))
            assert not forged["success"] and forged["error"].startswith("error unknown_datasource\n")
    finally:
        reset_path_manager()


@pytest.fixture
def sales_reader(tmp_path, monkeypatch):
    """The same metric name must resolve against the requested source on every call."""

    reset_path_manager()
    _use_deterministic_embeddings(monkeypatch)
    sources = {}
    for name, jan, feb in (("east", 37, 74), ("west", 700, 77), ("private_source", 999, 0)):
        database = tmp_path / f"warehouse_{name}.sqlite"
        with sqlite3.connect(database) as db:
            db.executescript(
                "CREATE TABLE orders(order_id INTEGER PRIMARY KEY,region TEXT,amount REAL, day DATE);"
                f"INSERT INTO orders VALUES(1,'a',{jan},'2024-01-01'),(2,'b',{feb},'2024-02-01');"
            )
        sources[name] = {"type": "sqlite", "uri": str(database), "default": name == "east"}

    try:
        with isolated_connectors():
            config = product_config(tmp_path, "http://127.0.0.1:1", datasources=sources)
            monkeypatch.chdir(config.project_root)
            for name in ("east", "west"):
                config.current_datasource = name
                author = SemanticModelingAgenticNode(agent_config=config, execution_mode="workflow")
                target = f"subject/semantic_models/{name}/{name}_model.yml"
                edit = author.semantic_model_editing_tools
                orders = _orders_dataset()
                orders["fields"].append({"name": "day", "expression": {"sql": "day"}, "dimension": {"is_time": True}})
                dataset = edit.upsert_osi_datasets(target, json.dumps([orders]), create_model_name=f"{name}_model")
                assert dataset.success == 1, dataset.error
                metric = _revenue_metric()
                metric["nonportable_extensions"][0]["data"]["subject_path"] = [name, "orders"]
                saved = edit.upsert_osi_metrics(target, json.dumps([metric]))
                assert saved.success == 1, saved.error
                assert author._finalize_selected_osi_artifact() == f"subject/semantic_models/{name}/{name}_model.yml"

            config.current_datasource = "east"
            config.agentic_nodes["sales_reader"] = {
                "system_prompt": "ask_metrics",
                "scoped_context": {
                    "datasource": "east",
                    "subjects_by_datasource": {
                        ds: [{"kind": "metric", "path": [ds], "include_descendants": True}] for ds in ("east", "west")
                    },
                    "tables_by_datasource": {"east": "*", "west": ""},
                },
            }
            reader = AskMetricsAgenticNode(
                node_id="sales_reader",
                node_type="ask_metrics",
                description="Read sales",
                node_name="sales_reader",
                agent_config=config,
                execution_mode="workflow",
                session_id="sales_session",
            )
            yield reader
    finally:
        reset_path_manager()


@pytest.mark.parametrize("node_name", [None, "gen_sql"])
def test_gen_sql_table_routing_does_not_grant_metric_access(sales_reader, node_name):
    from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
    from datus.schemas.gen_sql_agentic_node_models import GenSQLNodeInput

    config = sales_reader.agent_config
    config.agentic_nodes["gen_sql"] = {
        "tools": "db_tools.execute_sql,semantic_tools.query_metrics,context_search_tools.search_metrics",
        "scoped_context": {"datasource": "east", "tables_by_datasource": {"east": "*", "west": "*"}},
    }
    node = GenSQLAgenticNode(
        node_id="sql",
        node_name=node_name,
        node_type="gen_sql",
        description="Query orders",
        agent_config=config,
        execution_mode="workflow",
    )
    node.input = GenSQLNodeInput(user_message="Query orders", datasource="west")
    reminder = node._build_datasource_reminder(node.input)
    assert "Pass datasource='west'" in reminder
    assert "Metric tools still default to 'east'" in reminder
    sql = node.db_func_tool.execute_sql("SELECT SUM(amount) AS total FROM orders", datasource="west")
    assert sql.success == 1, sql.error
    assert float(next(csv.DictReader(io.StringIO(sql.result["compressed_data"])))["total"]) == 777

    search = node.context_search_tools.search_metrics("revenue", datasource="west")
    assert search.success == 0 and "outside the subject scope" in search.error
    query = _call(node, "query_metrics", metrics=["revenue"], datasource="west")
    assert query.success == 0 and query.error.startswith("error unknown_datasource\n")
    assert _revenue(node) == 111


def test_ask_metrics_routes_two_models_in_one_session(sales_reader):
    from copy import copy

    reader = sales_reader
    config = reader.agent_config
    for ds, expected in (("east", 111), ("west", 777), ("east", 111)):
        assert _revenue(reader, datasource=ds) == expected
    assert config.current_datasource == "east"
    schemas = {tool.name: tool.params_json_schema for tool in reader.tools}
    for name in (
        "query_metrics",
        "list_metrics",
        "get_metric",
        "get_dataset",
        "attribute_metrics",
        "attribute_dimensions",
    ):
        assert "datasource" in schemas[name]["properties"], name
    for name in ("list_subject_tree", "search_metrics"):
        options = schemas[name]["properties"]["datasource"]["anyOf"]
        assert {"type": "null"} in options
        assert next(opt for opt in options if opt["type"] == "string")["enum"] == ["east", "west"]
        description = schemas[name]["properties"]["datasource"]["description"]
        assert ("pagination" in description) == ("offset" in schemas[name]["properties"]), name
    prompt = reader._get_system_prompt()
    assert "west" in prompt and "private_source" not in prompt
    assert "scoped to the current datasource" not in prompt
    for ds in ("east", "west"):
        tree = reader.list_subject_tree(datasource=ds)
        assert tree.success == 1, tree.error
        assert tree.result["entries"] == [{"path": [ds, "orders"], "metrics": ["revenue"]}]
    denied_query = _call(reader, "query_metrics", metrics=["revenue"], datasource="private_source")
    assert denied_query.success == 0 and denied_query.error.startswith("error unknown_datasource\n")
    denied = reader.list_subject_tree(datasource="private_source")
    assert denied.success == 0 and "outside the subject scope" in denied.error
    assert reader.list_subject_tree().result["entries"] == [{"path": ["east", "orders"], "metrics": ["revenue"]}]

    west = copy(config)
    west.current_datasource = "west"
    author = SemanticModelingAgenticNode(agent_config=west, execution_mode="workflow")
    target = "subject/semantic_models/west/west_model.yml"
    order_count = {
        "name": "order_count",
        "expression": {"sql": "COUNT(order_id)"},
        "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"subject_path": ["west", "orders"]}}],
    }
    saved = author.semantic_model_editing_tools.upsert_osi_metrics(target, [order_count], dataset="orders")
    assert saved.success == 1, saved.error
    assert author._finalize_selected_osi_artifact() == target

    reader._prepare_turn_tools()
    assert _metric_value(reader, "orders.order_count", datasource="west") == 2
    west_catalog = _call(reader, "list_metrics", datasource="west")
    assert west_catalog.success == 1, west_catalog.error
    assert _catalog_names(west_catalog.result) == {"revenue", "orders.order_count"}
    east_catalog = _call(reader, "list_metrics", datasource="east")
    assert east_catalog.success == 1, east_catalog.error
    assert _catalog_names(east_catalog.result) == {"revenue"}
    assert _call(reader, "query_metrics", metrics=["orders.order_count"], datasource="east").success == 0
    assert config.current_datasource == "east"


def test_ask_metrics_refreshes_metric_catalog_on_switch(sales_reader):
    reader = sales_reader
    assert _revenue(reader) == 111
    reader.agent_config.current_datasource = "west"
    reader._prepare_turn_tools()
    assert reader.list_subject_tree().result["entries"] == [{"path": ["west", "orders"], "metrics": ["revenue"]}]
    assert _revenue(reader) == 777


@pytest.mark.asyncio
async def test_ask_metrics_rechecks_startup_on_source_change(sales_reader, monkeypatch):
    reader = sales_reader

    def open_runtime(agent_config, **kwargs):
        if agent_config.current_datasource == "east":
            raise RuntimeError("east offline")
        return SemanticTools(agent_config=agent_config, **kwargs)

    monkeypatch.setattr("datus.agent.node.ask_metrics_agentic_node.SemanticTools", open_runtime)
    reader.setup_tools()
    with pytest.raises(DatusException, match="east offline"):
        await reader._before_stream(None)

    reader.input = AskMetricsNodeInput(user_message="Revenue?", datasource="west")
    await reader._before_stream(None)
    reader._prepare_turn_tools()
    assert _revenue(reader) == 777

    reader.input = AskMetricsNodeInput(user_message="Revenue?", datasource="east")
    with pytest.raises(DatusException, match="east offline"):
        await reader._before_stream(None)


def test_ask_metrics_search_follows_pinned_turn_source(sales_reader):
    from copy import copy

    reader = sales_reader
    reader.agent_config.set_runtime_db_context(datasource="west")
    reader._prepare_turn_tools()
    # The turn mounts what the agent type is documented to have: the engine's own tools for metrics.
    supported = tool_reference("ask_metrics")
    mounted = [tool.name for tool in reader.tools]
    metric_tools = {name for name in mounted if reader.tool_registry.get(name) == "semantic_tools"}
    assert metric_tools == set(supported["tool_types"]["semantic_tools"]["tools"])
    assert {f"semantic_tools.{name}" for name in metric_tools} <= set(supported["default_tools"])
    assert _revenue(reader) == 777
    result = reader.context_search_tools.search_metrics("revenue")
    assert result.success == 1, result.error
    assert [row["subject_path"] for row in result.result] == [["west", "orders"]]
    assert reader.list_subject_tree().result["entries"] == [{"path": ["west", "orders"], "metrics": ["revenue"]}]

    # Return to the default while the author updates west, then pin a fresh west turn.
    reader.agent_config.set_runtime_db_context()
    reader._prepare_turn_tools()
    assert reader.list_subject_tree().result["entries"] == [{"path": ["east", "orders"], "metrics": ["revenue"]}]
    west = copy(reader.agent_config)
    west.current_datasource = "west"
    author = SemanticModelingAgenticNode(agent_config=west, execution_mode="workflow")
    target = "subject/semantic_models/west/west_model.yml"
    order_count = {
        "name": "order_count",
        "expression": {"sql": "COUNT(order_id)"},
        "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"subject_path": ["west", "orders"]}}],
    }
    saved = author.semantic_model_editing_tools.upsert_osi_metrics(target, [order_count], dataset="orders")
    assert saved.success == 1, saved.error
    assert author._finalize_selected_osi_artifact() == target

    reader.agent_config.set_runtime_db_context(datasource="west")
    reader._prepare_turn_tools()
    exact = reader.context_search_tools.search_metrics("ORDERS.ORDER_COUNT")
    assert exact.success == 1, exact.error
    assert exact.result[0]["name"] == "orders.order_count"
    assert exact.result[0]["subject_path"] == ["west", "orders"]
    tree = reader.list_subject_tree()
    assert tree.success == 1, tree.error
    (entry,) = tree.result["entries"]
    assert entry["path"] == ["west", "orders"]
    assert set(entry["metrics"]) == {"revenue", "orders.order_count"}
    assert reader.agent_config.current_datasource == "east"


def _check_west_metrics(reader, pinned):
    reader.input = AskMetricsNodeInput(user_message="How much did we sell?", datasource="east" if pinned else "west")
    reader._prepare_turn_tools()
    message = reader._build_enhanced_message(reader.input)
    assert "Current datasource: west" in message and "database: warehouse_west" in message
    assert reader.list_subject_tree().result["entries"] == [{"path": ["west", "orders"], "metrics": ["revenue"]}]
    assert _revenue(reader) == 777
    assert reader.agent_config.current_datasource == "east"


def _check_return_to_default(reader):
    reader.agent_config.set_runtime_db_context()
    reader.input = AskMetricsNodeInput(user_message="Back to the default")
    reader._prepare_turn_tools()
    assert reader.list_subject_tree().result["entries"] == [{"path": ["east", "orders"], "metrics": ["revenue"]}]


@pytest.mark.parametrize("pinned", [False, True])
def test_ask_metrics_turn_source_drives_catalog_and_metrics_without_sql(sales_reader, pinned):
    if pinned:
        sales_reader.agent_config.set_runtime_db_context(datasource="west", database="warehouse_west")
    _check_west_metrics(sales_reader, pinned)
    search = sales_reader.context_search_tools.search_metrics("revenue")
    assert search.success == 1, search.error
    assert [row["subject_path"] for row in search.result] == [["west", "orders"]]
    _check_return_to_default(sales_reader)


@pytest.mark.parametrize("pinned", [False, True])
def test_ask_metrics_turn_source_drives_catalog_metrics_and_sql(sales_reader, pinned):
    config = sales_reader.agent_config
    for source in ("east", "west"):
        ReferenceTemplateRAG(config, datasource_id=source).store_batch(
            [
                {
                    "id": f"{source}_orders",
                    "name": "revenue",
                    "subject_path": ["Sales"],
                    "template": f"SELECT '{source}' AS origin, SUM(amount) AS total FROM orders",
                    "parameters": "[]",
                    "summary": "Order totals",
                    "search_text": "Order totals",
                }
            ]
        )
    # Exercise both an existing SQL tool and the template tool's fallback connector.
    tools = ["db_tools.execute_sql", "reference_template_tools.execute_reference_template"]
    if not pinned:
        tools.reverse()
    config.agentic_nodes["sales_reader"]["tools"] = [*tools, "semantic_tools.query_metrics"]
    config.agentic_nodes["sales_reader"]["scoped_context"]["tables_by_datasource"]["west"] = "*"
    if pinned:
        config.set_runtime_db_context(datasource="west", database="warehouse_west")
    reader = AskMetricsAgenticNode(
        node_id="reader",
        node_type="ask_metrics",
        description="Read sales",
        node_name="sales_reader",
        agent_config=config,
        execution_mode="workflow",
    )
    _check_west_metrics(reader, pinned)
    sql = reader.db_func_tool.execute_sql("SELECT SUM(amount) AS total FROM orders")
    assert sql.success == 1, sql.error
    assert sql.execution_context["datasource"] == "west"
    assert float(next(csv.DictReader(io.StringIO(sql.result["compressed_data"])))["total"]) == 777
    # A small result fits the preview budget, which no longer depends on the model.
    assert (sql.result["is_compressed"], sql.result["removed_columns"]) == (False, [])
    execute = reader.reference_template_tools.execute_reference_template
    result = execute(["Sales"], "revenue", "{}")
    assert result.success == 1, result.error
    row = next(csv.DictReader(io.StringIO(result.result["query_result"]["compressed_data"])))
    assert (row["origin"], float(row["total"])) == ("west", 777)
    mismatch = execute(["Sales"], "revenue", "{}", datasource="east")
    assert mismatch.success == 0 and "west" in mismatch.error
    assert config.current_datasource == "east"
    _check_return_to_default(reader)
    result = reader.reference_template_tools.execute_reference_template(["Sales"], "revenue", "{}")
    assert result.success == 1, result.error
    row = next(csv.DictReader(io.StringIO(result.result["query_result"]["compressed_data"])))
    assert (row["origin"], float(row["total"])) == ("east", 111)


@pytest.mark.parametrize("revocation", ["subject", "project"])
def test_ask_metrics_denies_revoked_default(sales_reader, revocation):
    reader = sales_reader
    scope = reader.agent_config.agentic_nodes["sales_reader"]["scoped_context"]
    if revocation == "subject":
        scope["subjects_by_datasource"].pop("east")
    else:
        reader.agent_config.services.datasources.pop("east")
    search = reader.context_search_tools
    for result in (
        reader.list_subject_tree(),
        search.list_subject_tree(),
        search.search_metrics("revenue"),
        search.search_reference_sql("orders"),
        search.get_reference_sql(["east"], "orders"),
    ):
        assert not result.success and "outside the subject scope" in result.error
    for name, arguments in (("get_dataset", {"name": "orders"}), ("query_metrics", {"metrics": ["revenue"]})):
        denied = _call(reader, name, **arguments)
        assert not denied.success and denied.error.startswith("error unknown_datasource\n")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested,grouped,denied",
    [
        (None, False, "east"),
        ("private_source", True, "private_source"),
        ("warehouse_west", True, "warehouse_west"),
        ("west", False, "west"),
    ],
)
async def test_ask_metrics_rejects_unbound_turn_before_model_request(sales_reader, requested, grouped, denied):
    reader = sales_reader
    config = reader.agent_config
    if not grouped:
        config.agentic_nodes["sales_reader"].pop("scoped_context")
    if requested is None:
        config.services.datasources.pop("east")
    reader.input = AskMetricsNodeInput(user_message="What is our revenue?", datasource=requested)
    async for _ in reader.execute_stream(ActionHistoryManager()):
        pass
    assert reader.result.success is False
    assert f"Datasource '{denied}' is outside the subject scope" in reader.result.error


@pytest.mark.parametrize(
    "name, arguments", [("attribute_metrics", {}), ("attribute_dimensions", {"dimensions": ["orders.region"]})]
)
def test_ask_metrics_attribution_uses_requested_model(sales_reader, name, arguments):
    arguments = {
        "metric": "revenue",
        "baseline": {"start": "2024-01-01", "end": "2024-02-01"},
        "current": {"start": "2024-02-01", "end": "2024-03-01"},
        **arguments,
    }
    for source, expected in (({"datasource": "west"}, "700 → 77"), ({}, "37 → 74")):
        result = _call(sales_reader, name, **arguments, **source)
        assert result.success == 1, result.error
        assert expected in result.result
    denied = _call(sales_reader, name, **arguments, datasource="private_source")
    assert denied.success == 0 and denied.error.startswith("error unknown_datasource\n")
    assert sales_reader.agent_config.current_datasource == "east"


def test_ask_metrics_tree_does_not_read_reference_sql(sales_reader, monkeypatch):
    from datus.storage.reference_sql.store import ReferenceSqlRAG

    def ambiguous_sql(*args, **kwargs):
        raise ValueError("Ambiguous reference SQL scope")

    monkeypatch.setattr(ReferenceSqlRAG, "search_all_reference_sql", ambiguous_sql)
    generic = sales_reader.context_search_tools.list_subject_tree(datasource="west")
    assert generic.success == 0 and "Ambiguous reference SQL scope" in generic.error
    tree = sales_reader.list_subject_tree(datasource="west")
    assert tree.success == 1, tree.error
    assert tree.result["entries"] == [{"path": ["west", "orders"], "metrics": ["revenue"]}]
