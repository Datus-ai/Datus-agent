# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Integration coverage for the unified Dosi semantic-modeling node."""

from __future__ import annotations

import json
import os
import sqlite3

import pytest
import yaml
from lancedb.embeddings import register
from lancedb.embeddings.base import TextEmbeddingFunction

from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
from datus.configuration.agent_config import AgentConfig, NodeConfig
from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus
from datus.schemas.semantic_agentic_node_models import SemanticNodeInput
from datus.storage import embedding_models
from datus.storage.embedding_models import EmbeddingModel
from datus.storage.metric.store import MetricRAG
from datus.storage.registry import clear_storage_registry, configure_storage_defaults, get_storage_defaults
from datus.storage.semantic_dataset.store import SemanticDatasetRAG
from datus.tools.permission.profiles import get_profile
from datus.utils.path_manager import DatusPathManager
from tests.helpers.product_acceptance import ModelServer, answer, isolated_connectors, tool_call
from tests.unit_tests.plugins.conftest import plugin_env as plugin_env

pytestmark = [pytest.mark.nightly, pytest.mark.product_e2e]


def _call(node, tool, /, **arguments):
    """One call of an engine tool as the agent of ``node`` makes it."""
    return node.semantic_tools.engine_tools().call(tool, arguments)


def _metric_value(node, metric, **arguments) -> float:
    """The value of a metric over all rows, as ``query_metrics`` answers it."""
    result = _call(node, "query_metrics", metrics=[metric], **arguments)
    assert result.success == 1, result.error
    return float(result.result.splitlines()[-1])


def _catalog_names(tree: str) -> set[str]:
    """The metrics of a ``list_metrics`` tree: a line that ends in a colon is a model or a directory."""
    lines = [line.strip() for line in tree.splitlines()]
    return {line.split()[0] for line in lines if line and not line.endswith(":") and not line.startswith("datasource:")}


def _use_dosi(agent_config, project_root):
    agent_config._project_root = project_root.resolve()
    agent_config.path_manager = DatusPathManager(
        agent_config.home,
        project_name=agent_config.project_name,
        project_root=str(project_root),
    )
    return agent_config


@register("nightly_dosi_test")
class _DeterministicEmbeddings(TextEmbeddingFunction):
    def ndims(self) -> int:
        return 4

    def generate_embeddings(self, texts, *args, **kwargs):
        del args, kwargs
        vectors = []
        for text in texts:
            buckets = [0.0, 0.0, 0.0, 0.0]
            for index, value in enumerate(str(text).encode("utf-8")):
                buckets[index % 4] += float(value)
            scale = sum(buckets) or 1.0
            vectors.append([value / scale for value in buckets])
        return vectors


def _use_deterministic_embeddings(monkeypatch) -> None:
    model = EmbeddingModel("nightly-dosi", 4, registry_name="nightly-dosi")
    model._model = _DeterministicEmbeddings.create()
    monkeypatch.setattr(
        embedding_models,
        "EMBEDDING_MODELS",
        {
            name: model
            for name in (
                "database",
                "document",
                "metric",
                "reference_sql",
                "semantic_model",
                "subject",
            )
        },
    )
    configure_storage_defaults()
    clear_storage_registry()


@pytest.fixture
def restore_storage_defaults():
    """Restore process-wide storage state after deterministic P0 tests."""
    defaults = get_storage_defaults()
    try:
        yield
    finally:
        configure_storage_defaults(**defaults)
        clear_storage_registry()


def _deterministic_dosi_config(tmp_path, monkeypatch, *, base_url: str = "http://127.0.0.1:1") -> AgentConfig:
    _use_deterministic_embeddings(monkeypatch)
    database = tmp_path / "orders.sqlite"
    with sqlite3.connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                region TEXT NOT NULL,
                amount REAL NOT NULL
            );
            INSERT INTO orders VALUES
                (1, 'east', 100.0),
                (2, 'west', 150.0),
                (3, 'east', 200.0);
            """
        )

    config = AgentConfig(
        nodes={"semantic": NodeConfig(model="mock", input=None)},
        home=str(tmp_path / "home"),
        project_name="nightly_dosi",
        project_root=str(tmp_path / "workspace"),
        target="mock",
        models={
            "mock": {
                "type": "openai",
                "api_key": "unused",
                "model": "unused",
                "base_url": base_url,
            }
        },
        services={
            "datasources": {
                "orders": {
                    "type": "sqlite",
                    "uri": str(database),
                    "default": True,
                }
            },
        },
    )
    config.current_datasource = "orders"
    return config


def _orders_dataset() -> dict:
    return {
        "name": "orders",
        "description": "Nightly Dosi orders",
        "source": "main.orders",
        "primary_key": ["order_id"],
        "fields": [
            {"name": "order_id", "expression": {"sql": "order_id"}},
            {"name": "region", "expression": {"sql": "region"}, "dimension": {}},
            {"name": "amount", "expression": {"sql": "amount"}},
        ],
    }


def _revenue_metric() -> dict:
    return {
        "name": "revenue",
        "description": "Total order revenue",
        "expression": {"sql": "SUM(orders.amount)"},
        "nonportable_extensions": [
            {
                "vendor_name": "DATUS",
                "data": {"v": "1.4", "dataset": "orders", "subject_path": ["sales", "orders"]},
            }
        ],
    }


@pytest.mark.acceptance
def test_dosi_authoring_validates_reconciles_and_queries_without_llm(
    tmp_path,
    monkeypatch,
    restore_storage_defaults,
):
    """Cover the documented Dosi authoring contract through Agent-owned tools."""
    config = _deterministic_dosi_config(tmp_path, monkeypatch)
    node = SemanticModelingAgenticNode(agent_config=config, execution_mode="workflow")

    # Temporary input can inform authoring but must not become a model or a lock target.
    scratch = tmp_path / "session-input"
    scratch.mkdir()
    (scratch / "input.yml").write_text("name: orders")
    files = node._make_filesystem_tool(session_tmp_dir_provider=lambda: scratch, strict=True)
    reference = str(scratch / "input.yml")
    assert files.read_file(reference).result == "name: orders"
    refused = files.edit_file(reference, "orders", "rewritten")
    assert refused.success == 0 and "Read-only" in refused.error
    assert list(scratch.iterdir()) == [scratch / "input.yml"]
    assert (scratch / "input.yml").read_text() == "name: orders"

    target = "subject/semantic_models/orders/orders_model.yml"
    dataset_result = node.semantic_model_editing_tools.upsert_osi_datasets(
        target, json.dumps([_orders_dataset()]), create_model_name="orders_model"
    )
    metric = {**_revenue_metric(), "display_name": "Gross sales"}
    metric_result = node.semantic_model_editing_tools.upsert_osi_metrics(target, json.dumps([metric]))
    assert dataset_result.success == 1, dataset_result.error
    assert metric_result.success == 1, metric_result.error

    public_path = node._finalize_selected_osi_artifact()
    assert public_path == "subject/semantic_models/orders/orders_model.yml"
    assert config.path_manager.project_root.joinpath(public_path).is_file()

    catalog = node.semantic_tools.engine_tools().call("list_metrics", {})
    assert catalog.success == 1, catalog.error
    assert "revenue -- Gross sales" in catalog.result
    assert _catalog_names(catalog.result) == {"revenue"}

    dry_run = node.semantic_tools.query_metrics(metrics=["revenue"], dry_run=True)
    assert dry_run.success == 1, dry_run.error
    assert "main.orders" in dry_run.result["metadata"]["sql"]

    live = node.semantic_tools.query_metrics(metrics=["revenue"])
    assert live.success == 1, live.error
    cached = live.result
    assert cached["columns"] == ["revenue"]
    rows = cached["data"]
    assert len(rows) == 1
    assert float(rows[0]["revenue"]) == 450.0

    validated = node.semantic_tools.validate_semantic(scope="all")
    assert validated.success == 1, validated.error

    semantic_rag = SemanticDatasetRAG(config)
    metric_rag = MetricRAG(config)
    assert semantic_rag.get_size() == 1
    assert {item["name"] for item in semantic_rag.list_fields("orders_model", "orders")} == {
        "amount",
        "order_id",
        "region",
    }
    assert metric_rag.get_metrics_size() == 1
    assert [item["name"] for item in metric_rag.search_all_metrics()] == ["revenue"]

    node.authoring_session.begin_turn()
    order_count = {
        "name": "order_count",
        "display_name": "ON",
        "expression": {"sql": "COUNT(order_id)"},
        "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"subject_path": ["sales", "orders"]}}],
    }
    local = node.semantic_model_editing_tools.upsert_osi_metrics(target, [order_count], dataset="orders")
    assert local.success == 1, local.error
    assert local.result["created"] == ["orders.order_count"]
    assert node._finalize_selected_osi_artifact() == public_path
    catalog = node.semantic_tools.engine_tools().call("list_metrics", {})
    assert catalog.success == 1, catalog.error
    assert _catalog_names(catalog.result) == {"revenue", "orders.order_count"}
    assert "orders.order_count -- ON" in catalog.result
    assert "revenue -- Gross sales" in catalog.result
    count = node.semantic_tools.query_metrics(metrics=["orders.order_count"])
    assert count.success == 1, count.error
    count_rows = count.result["data"]
    assert [int(row["order_count"]) for row in count_rows] == [3]
    assert {item["name"] for item in metric_rag.search_all_metrics()} == {"revenue", "orders.order_count"}

    runtime = node.semantic_tools.runtime
    source = runtime.read_metric_source("revenue")
    assert source.semantic_model == "orders_model"
    edited = yaml.safe_load(source.text)
    edited["description"] = "Edited order revenue"
    mutation = runtime.write_metric_source("revenue", yaml.safe_dump(edited, sort_keys=False))
    assert mutation.affected_paths == [source.file_path]
    assert runtime.read_metric_source("revenue").text.find("Edited order revenue") >= 0

    local_source = runtime.read_metric_source("orders.order_count")
    assert local_source.file_path == source.file_path
    local_metric = yaml.safe_load(local_source.text)
    assert local_metric["name"] == "order_count" and local_metric["display_name"] == "ON"
    local_metric["description"] = "Number of orders"
    updated = runtime.write_metric_source("orders.order_count", yaml.safe_dump(local_metric, sort_keys=False))
    assert updated.affected_paths == [source.file_path]
    assert yaml.safe_load(runtime.read_metric_source("orders.order_count").text) == local_metric
    removed = runtime.delete_metric_source("orders.order_count")
    assert removed.deleted is True and removed.affected_paths == [source.file_path]
    remaining = yaml.safe_load(config.path_manager.project_root.joinpath(public_path).read_text())
    assert not remaining["datasets"][0].get("metrics")
    assert remaining["metrics"] == [edited]

    deletion = runtime.delete_metric_source("revenue")
    assert deletion.deleted is True
    assert deletion.affected_paths == [source.file_path]
    assert "revenue" not in config.path_manager.project_root.joinpath(public_path).read_text()


@pytest.mark.asyncio
async def test_interactive_semantic_delivery_publishes_model_and_syncs_kb(
    tmp_path, monkeypatch, restore_storage_defaults
):
    """A delivery tool call publishes both model-level and dataset-scoped metrics through the host."""
    target = "subject/semantic_models/orders/orders_model.yml"
    summary = "Published the orders model with revenue and order count."
    with isolated_connectors(), ModelServer().running() as server:
        config = _deterministic_dosi_config(tmp_path, monkeypatch, base_url=server.url)
        config.active_profile_name = "dangerous"
        config.permissions_config = get_profile("dangerous")
        server.enqueue(
            tool_call(
                "upsert_osi_datasets",
                {"path": target, "datasets_json": [_orders_dataset()], "create_model_name": "orders_model"},
                "dataset",
            ),
            tool_call("upsert_osi_metrics", {"path": target, "metrics_json": [_revenue_metric()]}, "metric"),
            tool_call(
                "upsert_osi_metrics",
                {
                    "path": target,
                    "dataset": "orders",
                    "metrics_json": [{"name": "order_count", "expression": {"sql": "COUNT(order_id)"}}],
                },
                "order_count",
            ),
            tool_call("validate", {}, "validate"),
            tool_call("submit_semantic_delivery", {"status": "generated", "output": summary}, "delivery"),
            answer("The revenue and order count definitions are ready for review."),
        )
        node = SemanticModelingAgenticNode(agent_config=config, execution_mode="interactive")
        node.input = SemanticNodeInput(user_message="Create and publish revenue and order count for the orders table.")
        try:
            actions = [action async for action in node.execute_stream(ActionHistoryManager())]
            successful_tools = {
                action.action_type
                for action in actions
                if action.role == ActionRole.TOOL and action.status == ActionStatus.SUCCESS
            }
            assert {"upsert_osi_datasets", "upsert_osi_metrics", "validate", "submit_semantic_delivery"} <= (
                successful_tools
            )
            assert actions[-1].status == ActionStatus.SUCCESS, actions[-1].output
            assert actions[-1].output["status"] == "generated"
            assert actions[-1].output["response"] == summary
            assert actions[-1].output["semantic_models"] == [target]
            assert config.path_manager.project_root.joinpath(target).is_file()
            assert {item["name"] for item in SemanticDatasetRAG(config).list_fields("orders_model", "orders")} == {
                "amount",
                "order_id",
                "region",
            }
            assert sorted(item["name"] for item in MetricRAG(config).search_all_metrics()) == [
                "orders.order_count",
                "revenue",
            ]
            checkpoints = config.path_manager.project_root / ".datus" / "semantic_checkpoints"
            assert not list(checkpoints.rglob("*.json"))
        finally:
            await node.aclose()


@pytest.mark.acceptance
@pytest.mark.asyncio
async def test_repeated_unknown_metric_stops_openai_compatible_model_stream(
    tmp_path, monkeypatch, restore_storage_defaults
):
    """Stop a real SDK run at the tool failure cap and release its model stream."""
    with isolated_connectors(), ModelServer().running() as server:
        config = _deterministic_dosi_config(tmp_path, monkeypatch, base_url=server.url)
        config.workflow_permission_profile = "dangerous"
        models = config.path_manager.semantic_model_path("orders")
        models.mkdir(parents=True, exist_ok=True)
        (models / "orders.yml").write_text(
            yaml.safe_dump(
                {
                    "version": "0.3.0.dev0",
                    "name": "sales",
                    "datasets": [_orders_dataset()],
                    "metrics": [_revenue_metric()],
                }
            )
        )
        server.enqueue(*(tool_call("get_metric", {"name": "missing"}, f"get_{i}") for i in range(4)))
        node = SemanticModelingAgenticNode(agent_config=config, execution_mode="workflow")
        node.input = SemanticNodeInput(user_message="Find the missing metric.")
        try:
            actions = [action async for action in node.execute_stream(ActionHistoryManager())]
            assert len(server.requests) == 4
            assert actions[-1].status == ActionStatus.FAILED
            assert "repeated tool failures" in actions[-1].output["response"]
            assert "missing" in actions[-1].output["response"]
        finally:
            await node.aclose()


def test_semantic_modeling_scopes_share_one_real_project_workspace(nightly_agent_config, tmp_path):
    config = _use_dosi(nightly_agent_config, tmp_path)

    full_node = SemanticModelingAgenticNode(
        agent_config=config,
        execution_mode="workflow",
        authoring_scope="full",
    )
    datasets_node = SemanticModelingAgenticNode(
        agent_config=config,
        execution_mode="workflow",
        authoring_scope="datasets",
    )

    assert full_node.get_node_name() == "semantic_modeling"
    assert full_node.filesystem_func_tool.config.root_path == str(config.path_manager.subject_dir.parent)
    assert config.path_manager.semantic_model_path(config.current_datasource).is_relative_to(
        config.path_manager.subject_dir / "semantic_models"
    )

    full_tools = {tool.name for tool in full_node.tools}
    datasets_tools = {tool.name for tool in datasets_node.tools}
    assert {"upsert_osi_datasets", "delete_osi_datasets", "upsert_osi_metrics", "delete_osi_metrics"} <= full_tools
    assert {"upsert_osi_datasets", "delete_osi_datasets"} <= datasets_tools
    assert {"upsert_osi_metrics", "delete_osi_metrics"}.isdisjoint(datasets_tools)


@pytest.mark.asyncio
@pytest.mark.timeout(600)
async def test_semantic_modeling_authors_one_queryable_dosi_model_with_real_llm(
    nightly_agent_config,
    tmp_path,
    monkeypatch,
    restore_storage_defaults,
):
    """Smoke the complete LLM authoring loop after the deterministic contract."""
    assert os.environ.get("DEEPSEEK_API_KEY"), "Semantic modeling requires DEEPSEEK_API_KEY"
    _use_deterministic_embeddings(monkeypatch)
    nightly_agent_config.home = str(tmp_path / "home")
    config = _use_dosi(nightly_agent_config, tmp_path / "workspace")

    node = SemanticModelingAgenticNode(agent_config=config, execution_mode="workflow")
    node.input = SemanticNodeInput(
        user_message=(
            "Create one Dosi semantic model named nightly_school_counts for the main.schools table. "
            "Include the reusable dataset fields needed for a metric named school_count that counts schools. "
            "Validate it, reconcile it to the Knowledge Base, and return status generated.\n"
            "Reference calculation: How many schools are there?\n"
            "```sql\nSELECT COUNT(*) AS school_count FROM schools\n```"
        ),
        semantic_model_name="nightly_school_counts",
        business_domain="schools",
        fact_tables=["main.schools"],
        max_turns=30,
    )

    actions = [action async for action in node.execute_stream(ActionHistoryManager())]
    successful_tools = {
        action.action_type
        for action in actions
        if action.role == ActionRole.TOOL and action.status == ActionStatus.SUCCESS
    }
    assert {"upsert_osi_datasets", "upsert_osi_metrics"} <= successful_tools
    assert actions[-1].status == ActionStatus.SUCCESS, actions[-1].output
    assert actions[-1].output["success"] is True
    assert actions[-1].output["status"] == "generated"
    assert len(actions[-1].output["semantic_models"]) == 1

    model_path = config.path_manager.project_root / actions[-1].output["semantic_models"][0]
    assert model_path.is_file()
    found = node.filesystem_func_tool.glob(model_path.name, str(model_path.parent))
    assert found.success == 1, found.error
    assert found.result["files"] == actions[-1].output["semantic_models"]
    metric_catalog = node.semantic_tools.engine_tools().call("list_metrics", {})
    assert metric_catalog.success == 1, metric_catalog.error
    assert "school_count" in _catalog_names(metric_catalog.result)

    # Query the generated metric independently of the agent's final response.
    result = node.semantic_tools.query_metrics(metrics=["school_count"])
    assert result.success == 1, result.error
    cached = result.result
    rows = cached["data"]
    assert len(rows) == 1
    connector = node.db_func_tool.connector
    oracle = connector.execute_query("SELECT COUNT(*) AS school_count FROM schools", result_format="list")
    assert oracle.success is True, oracle.error
    assert float(rows[0]["school_count"]) == oracle.sql_return[0]["school_count"]


@pytest.mark.asyncio
@pytest.mark.timeout(180)
async def test_private_semantic_runtime_authors_queryable_model_with_real_llm(
    nightly_agent_config, tmp_path, monkeypatch, restore_storage_defaults, plugin_env
):
    """The model authors through selected native tools; a plain plugin finalizes via host."""
    from datus.agent.node.node_factory import create_interactive_node, create_node_input
    from datus.tools.permission.profiles import get_profile

    assert os.environ.get("DEEPSEEK_API_KEY"), "Semantic modeling requires DEEPSEEK_API_KEY"
    _use_deterministic_embeddings(monkeypatch)
    nightly_agent_config.home = str(tmp_path / "home")
    config = _use_dosi(nightly_agent_config, tmp_path / "workspace")
    plugin_env(
        "semantic-private-live",
        """manifest_version: 1
agents:
  semantic_modeling:
    description: Author semantic models and metrics.
    instructions: >-
      Author one Dosi semantic model using the required authoring specification.
      Inspect existing models before planning one exact target. Use dataset and metric
      upserts. Validate your work. Return a concise summary; the host handles UID and
      final validation and knowledge-base reconciliation.
    runtime_factory: '{pkg}.runtime:create_runtime'
""",
        files={
            "runtime.py": """
class Runtime:
    def __init__(self, host):
        self.host = host
    async def prepare_turn(self, context):
        await self.host.semantic_authoring.begin_draft()
    async def finalize(self, result, context):
        snapshot = await self.host.semantic_authoring.prepare()
        checked = await self.host.call_tool(
            "semantic_tools.validate", {}
        )
        if not checked["success"]:
            raise ValueError(checked["error"])
        path = snapshot["semantic_model_file"]
        read = await self.host.call_tool("filesystem_tools.read_file", {"path": path})
        if not read["success"] or path != snapshot["semantic_model_file"]:
            raise ValueError("The validated draft must be readable at its project-relative path")
        await self.host.semantic_authoring.publish({}, expected_revision=snapshot["artifact_sha256"])
        await self.host.semantic_authoring.reconcile()
        completed = await self.host.semantic_authoring.complete()
        return {"semantic_models": [completed["semantic_model_file"]], "status": "generated"}
def create_runtime(config, host):
    return Runtime(host)
"""
        },
    )
    config.active_profile_name = "dangerous"
    config.permissions_config = get_profile("dangerous")
    config.agentic_nodes["semantic_modeling"] = {
        "node_class": "configurable",
        "source": {"plugin": "semantic-private-live", "agent": "semantic_modeling"},
        "max_turns": 30,
        "tools": [
            "semantic_tools.list_existing_osi_semantic_models",
            "semantic_tools.plan_osi_semantic_model_target",
            "semantic_tools.upsert_osi_datasets",
            "semantic_tools.upsert_osi_metrics",
            "semantic_tools.validate",
            "filesystem_tools.read_file",
            "filesystem_tools.glob",
            "db_tools.execute_sql",
            "db_tools.describe_table",
        ],
        "scoped_context": {
            "datasource": config.current_datasource,
            "tables": "schools",
            "project_files": [f"subject/semantic_models/{config.current_datasource}/**"],
        },
    }
    node = create_interactive_node("semantic_modeling", config, execution_mode="workflow")
    node.input = create_node_input(
        "Create a Dosi model named private_school_counts for main.schools. Include a reusable schools dataset "
        "and a school_count metric that counts all schools. Validate it. "
        "Reference SQL: SELECT COUNT(*) AS school_count FROM schools",
        node,
    )
    try:
        actions = [action async for action in node.execute_stream()]
        assert node.result.success is True, node.result.error
        assert actions[-1].output["status"] == "generated"
        target = config.path_manager.project_root / actions[-1].output["semantic_models"][0]
        assert target.is_file()
        references = node.filesystem_func_tool.session_data_dir / "semantic_authoring"
        found = await node._host.call_tool(
            "filesystem_tools.glob", {"path": str(references), "pattern": "**/osi-core.yaml"}
        )
        assert found["success"] == 1, found["error"]
        assert found["result"]["files"] == [str(path) for path in references.rglob("osi-core.yaml")]
        assert len(found["result"]["files"]) == 1
        queried = node.semantic_tools.query_metrics(metrics=["school_count"])
        assert queried.success == 1, queried.error
        cached = queried.result
        rows = cached["data"]
        oracle = node._semantic_authoring_session.db_func_tool.connector.execute_query(
            "SELECT COUNT(*) AS school_count FROM schools", result_format="list"
        )
        assert oracle.success is True, oracle.error
        assert len(rows) == 1
        assert float(rows[0]["school_count"]) == oracle.sql_return[0]["school_count"]
    finally:
        await node.aclose()


@pytest.mark.acceptance
def test_dataset_metric_native_publication_and_source_recovery(tmp_path, monkeypatch, restore_storage_defaults):
    from datus.tools.semantic_tools.dosi.editing import prepare_metric_definitions
    from datus.tools.semantic_tools.metric_identity import metric_uid
    from datus.utils.ossie_format import load_osi_metric_yaml

    config = _deterministic_dosi_config(tmp_path, monkeypatch)
    node = SemanticModelingAgenticNode(config, execution_mode="workflow")
    editor = node.semantic_model_editing_tools
    path = "subject/semantic_models/orders/shop.yml"
    target = config.path_manager.project_root / path
    assert editor.upsert_osi_datasets(path, [_orders_dataset()], create_model_name="shop").success == 1
    local = {"name": "revenue", "expression": {"sql": "SUM(amount)"}, "display_name": "001"}
    result = editor.upsert_osi_metrics(path, [local], dataset="orders")
    assert result.success == 1, result.error
    assert result.result["created"] == ["orders.revenue"]
    assert node._finalize_selected_osi_artifact() == path
    prepared = prepare_metric_definitions(target.read_text(), ["orders.revenue"])
    assert prepared["valid"], prepared
    rag = MetricRAG(config)
    (row,) = rag.resolve_exact_metrics("orders.revenue")
    assert (row["name"], row["display_name"]) == ("orders.revenue", "001")
    runtime = node.semantic_tools.runtime
    source = runtime.read_metric_source("orders.revenue")
    original = load_osi_metric_yaml(source.text)
    assert original["name"] == "revenue"
    assert metric_uid(original) == row["uid"]
    assert runtime.delete_metric_source(source.name).deleted
    assert runtime.restore_metric_source(source).created
    restored = yaml.safe_load(target.read_text())
    assert restored["datasets"][0]["metrics"] == [original]
    assert not restored.get("metrics")
    node.authoring_session.begin_turn()
    assert node.bind_osi_semantic_model_target(path).success == 1
    check = node.generation_tools.check_semantic_object_exists
    assert check("orders.revenue", kind="metric").result["exists"] is True
    assert check("returns.revenue", kind="metric").result["exists"] is False
    removed = editor.delete_osi_semantic_model(path)
    assert removed.success == 1, removed.error
    assert removed.result["deleted_metrics"] == ["orders.revenue"]
    assert node._finalize_selected_osi_artifact() == path
    assert not target.exists()
    assert MetricRAG(config).resolve_exact_metrics("orders.revenue") == []


@pytest.mark.acceptance
def test_deliver_direct_expression_and_refuse_missing_reference(tmp_path, monkeypatch, restore_storage_defaults):
    from datus.tools.semantic_tools.metric_identity import metric_uid

    config = _deterministic_dosi_config(tmp_path, monkeypatch)
    with sqlite3.connect(tmp_path / "orders.sqlite") as db:
        db.executemany("INSERT INTO orders VALUES (?, 'east', ?)", [(i, 100) for i in range(4, 12)] + [(12, 180)])
    node = SemanticModelingAgenticNode(config, execution_mode="workflow")
    editor = node.semantic_model_editing_tools
    path = "subject/semantic_models/orders/shop.yml"
    target = config.path_manager.project_root / path
    assert editor.upsert_osi_datasets(path, [_orders_dataset()], create_model_name="shop").success == 1
    local = [
        {"name": "revenue", "expression": {"sql": "SUM(amount)"}},
        {"name": "order_count", "expression": {"sql": "COUNT(order_id)"}},
    ]
    assert editor.upsert_osi_metrics(path, local, dataset="orders").success == 1
    metric = {"name": "average_order", "expression": {"sql": "AGG(orders.revenue) / AGG(orders.order_count)"}}
    saved = editor.upsert_osi_metrics(path, [metric])
    assert saved.success == 1, saved.error
    before = target.read_bytes()
    rejected = editor.upsert_osi_metrics(
        path, [{"name": "average_order", "expression": {"sql": "AGG(orders.missing)"}}]
    )
    assert rejected.success == 0 and "missing" in rejected.error
    assert target.read_bytes() == before
    assert node._finalize_selected_osi_artifact() == path
    [written] = yaml.safe_load(target.read_text())["metrics"]
    uid = metric_uid(written)
    assert len(uid) == 24
    assert written == {**metric, "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"uid": uid}}]}
    result = node.semantic_tools.query_metrics(metrics=["average_order"])
    assert result.success == 1, result.error
    assert result.result["data"][0]["average_order"] == pytest.approx(119.1667, abs=0.0001)
