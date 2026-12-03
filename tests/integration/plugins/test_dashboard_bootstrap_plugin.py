# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Dashboard Bootstrap and managed Superset plugin P0 integration."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import os
from contextlib import ExitStack, closing
from pathlib import Path
from uuid import uuid4

import pytest
import yaml
from datus_bi_core import ChartSpec, DashboardSpec, DatasetSpec
from rich.console import Console

from datus.cli.bootstrap_bi_picker import BootstrapBiPicker
from datus.cli.bootstrap_bi_subagents import build_sub_agent_name
from datus.configuration.agent_config_loader import load_agent_config
from tests.conftest import TEST_CONF_DIR
from tests.integration.tools.test_bi_dashboard import (
    _create_adapter,
    _ensure_seed_dashboard,
    _find_superset_database_id,
)


def _print_mode_tool_calls(stdout: str) -> list[dict]:
    """Extract actual tool invocations from print-mode JSONL output."""
    calls = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        calls.extend(
            item["payload"]
            for item in payload.get("content", [])
            if item.get("type") == "call-tool" and isinstance(item.get("payload"), dict)
        )
    return calls


def _plugin_agent_document(home: Path, workspace: Path, superset_url: str) -> dict:
    return {
        "agent": {
            "home": str(home),
            "project_name": "nightly_dashboard_bootstrap",
            "project_root": str(workspace),
            "target": "mock",
            "models": {
                "mock": {
                    "type": "openai",
                    "api_key": "unused",
                    "model": "unused",
                    "base_url": "http://127.0.0.1:1",
                }
            },
            "nodes": {"chat": {"model": "mock"}},
            "plugins": {
                "superset": {
                    "local": {
                        "default": True,
                        "api_base_url": superset_url,
                        "auth_mode": "login",
                        "username": "admin",
                        "password": "admin",
                        "provider": "db",
                        "verify_ssl": True,
                        "timeout": 30,
                        "serving_datasource": "superset",
                        "serving_database_name": "superset_examples",
                    }
                }
            },
        }
    }


def _llm_agent_document(home: Path, workspace: Path, superset_url: str) -> dict:
    document = yaml.safe_load((TEST_CONF_DIR / "agent.yml").read_text(encoding="utf-8"))
    agent = document["agent"]
    agent["home"] = str(home)
    agent["project_name"] = "nightly_dashboard_bootstrap_llm"
    agent["project_root"] = str(workspace)
    agent["plugins"] = _plugin_agent_document(home, workspace, superset_url)["agent"]["plugins"]
    for datasource in agent["services"]["datasources"].values():
        datasource.pop("default", None)
    agent["services"]["datasources"]["superset"] = {
        "type": "postgresql",
        "host": os.environ.get("SUPERSET_POSTGRES_HOST", "127.0.0.1"),
        "port": os.environ.get("SUPERSET_POSTGRES_PORT", "5433"),
        "username": "superset",
        "password": "superset",
        "database": "superset_examples",
        "schema": "public",
        "default": True,
    }
    agent["services"]["bi_platforms"]["superset"]["api_base_url"] = superset_url
    return document


def _seed_dashboard(superset_url: str) -> tuple[int, str]:
    config = load_agent_config(
        config=str(TEST_CONF_DIR / "agent.yml"),
        datasource="superset",
        reload=True,
        force=True,
        yes=True,
    )
    config.dashboard_config["superset"].api_base_url = superset_url

    database = config.services.datasources["superset"]
    database.host = os.environ.get("SUPERSET_POSTGRES_HOST", database.host)
    database.port = os.environ.get("SUPERSET_POSTGRES_PORT", "5433")
    database.username = "superset"
    database.password = "superset"
    database.database = "superset_examples"
    database.schema = "public"

    item = {
        "platform": "superset",
        "api_base_url": superset_url,
        "dashboard_url": f"{superset_url}/superset/dashboard/datus-nightly-placeholder/",
        "dialect": "postgresql",
        "seed_dashboard": True,
    }
    picker = BootstrapBiPicker(config, Console(log_path=False, force_terminal=False))
    adapter = _create_adapter(picker, config, item)
    try:
        _ensure_seed_dashboard(adapter, item)
        dashboard_id = int(adapter.parse_dashboard_id(item["dashboard_url"]))
        dashboard = adapter.get_dashboard_info(dashboard_id)
        assert int(dashboard.id) == dashboard_id
        return dashboard_id, dashboard.name
    finally:
        adapter.close()


@pytest.mark.nightly
@pytest.mark.timeout(300)
def test_dashboard_bootstrap_installs_plugin_and_exports_verified_superset_queries(
    superset_plugin_source,
    managed_plugin_runtime,
    tmp_path,
):
    """Exercise source install, discovery, real Superset export, and manifest integrity."""
    assert importlib.util.find_spec("datus_superset_plugin") is None, (
        "P0 must not have a globally installed datus-superset-plugin fallback"
    )
    superset_url = os.environ.get("SUPERSET_URL", "http://127.0.0.1:8088").rstrip("/")
    dashboard_id, dashboard_name = _seed_dashboard(superset_url)

    installed = managed_plugin_runtime.install(superset_plugin_source)
    assert "superset" in installed.stdout

    datus_home = managed_plugin_runtime.home / ".datus"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    document = _plugin_agent_document(datus_home, workspace, superset_url)
    config_file = datus_home / "conf" / "agent.yml"
    config_file.parent.mkdir(parents=True)
    config_file.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    listed_plugins = managed_plugin_runtime.run("plugin", "list")
    assert "superset" in listed_plugins.stdout
    info = managed_plugin_runtime.run("plugin", "info", "superset")
    assert "entry:   datus_superset_plugin" in info.stdout
    installed_export_skill = (
        datus_home / "plugins" / "superset" / "datus_superset_plugin" / "skills" / "superset-query-export" / "SKILL.md"
    )
    assert installed_export_skill.is_file()
    assert "context export-dashboard" in installed_export_skill.read_text(encoding="utf-8")

    health = managed_plugin_runtime.run("superset", "--profile", "local", "status", "health", "-o", "json")
    assert json.loads(health.stdout) == "OK"

    dashboards = managed_plugin_runtime.run(
        "superset",
        "--profile",
        "local",
        "dashboards",
        "list",
        "--param",
        f'q={{"filters":[{{"col":"id","opr":"eq","value":{dashboard_id}}}]}}',
        "-o",
        "json",
    )
    dashboard_rows = json.loads(dashboards.stdout)["result"]
    assert [int(row["id"]) for row in dashboard_rows] == [dashboard_id]

    exported = managed_plugin_runtime.run(
        "superset",
        "--profile",
        "local",
        "context",
        "export-dashboard",
        str(dashboard_id),
        "--output-root",
        "reference_sql",
        "-o",
        "json",
        cwd=workspace,
    )
    export_result = json.loads(exported.stdout)
    assert export_result["failed"] == 0
    assert export_result["succeeded"] == 2

    output_dir = Path(export_result["output_dir"])
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["platform"] == "superset"
    assert manifest["profile"] == "local"
    assert int(manifest["dashboard"]["id"]) == dashboard_id
    assert manifest["dashboard"]["title"] == dashboard_name
    assert manifest["summary"] == {"total": 2, "succeeded": 2, "failed": 0}

    for query in manifest["queries"]:
        assert query["status"] == "ok"
        assert query["asset_id"]
        assert query["datasource"]
        sql_file = output_dir / query["file"]
        assert sql_file.is_file()
        sql_text = sql_file.read_text(encoding="utf-8")
        assert hashlib.sha256(sql_text.encode()).hexdigest() == query["sha256"]
        assert "SELECT" in sql_text.upper()

    source_text = "\n".join(path.read_text(encoding="utf-8") for path in (output_dir / "_source").glob("*.json"))
    assert '"password"' not in source_text.lower()
    assert '"access_token"' not in source_text.lower()


@pytest.mark.nightly
@pytest.mark.product_e2e
@pytest.mark.timeout(300)
def test_dashboard_bootstrap_real_llm_loads_skill_and_stops_at_manifest(
    superset_plugin_source,
    managed_plugin_runtime,
    tmp_path,
):
    """Manual real-model evaluation of the skill's confirmation boundary."""
    assert os.environ.get("DEEPSEEK_API_KEY"), "P0 Dashboard LLM smoke requires DEEPSEEK_API_KEY"
    assert importlib.util.find_spec("datus_superset_plugin") is None, (
        "P0 must not have a globally installed datus-superset-plugin fallback"
    )
    superset_url = os.environ.get("SUPERSET_URL", "http://127.0.0.1:8088").rstrip("/")
    dashboard_id, dashboard_name = _seed_dashboard(superset_url)
    managed_plugin_runtime.install(superset_plugin_source)

    datus_home = managed_plugin_runtime.home / ".datus"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    document = _llm_agent_document(datus_home, workspace, superset_url)
    config_file = datus_home / "conf" / "agent.yml"
    config_file.parent.mkdir(parents=True)
    config_file.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    prompt = (
        "Bootstrap reference SQL and metrics from the installed Superset plugin, profile local, "
        f"dashboard id {dashboard_id} ({dashboard_name}). Select every visible chart for both scopes. "
        "Do not run automatically: follow dashboard-bootstrap and stop after emitting the Generation Manifest."
    )
    result = managed_plugin_runtime.run(
        "--config",
        str(config_file),
        "--datasource",
        "superset",
        "--permission-mode",
        "dangerous",
        "--print",
        prompt,
        cwd=workspace,
        timeout=300,
    )
    tool_calls = _print_mode_tool_calls(result.stdout)
    assert any(
        call.get("toolName") == "load_skill" and call.get("toolParams", {}).get("skill_name") == "dashboard-bootstrap"
        for call in tool_calls
    )
    assert not any("export-dashboard" in json.dumps(call.get("toolParams", {})) for call in tool_calls)
    assert "dashboard-bootstrap" in result.stdout
    assert "Generation Manifest" in result.stdout
    assert dashboard_name in result.stdout
    assert not (workspace / "reference_sql").exists()
    assert not list(workspace.rglob("manifest.json"))


@pytest.fixture
def revenue_dashboard():
    """One source chart, with the same physical PostgreSQL endpoint visible to Superset and the Linux runner."""
    import psycopg2

    url = os.environ.get("SUPERSET_URL", "http://127.0.0.1:8088").rstrip("/")
    with (
        closing(
            psycopg2.connect(
                host=os.environ.get("SUPERSET_POSTGRES_HOST", "127.0.0.1"),
                port=os.environ.get("SUPERSET_POSTGRES_PORT", "5433"),
                user="superset",
                password="superset",
                dbname="superset_examples",
                connect_timeout=10,
            )
        ) as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            "SELECT host(inet_server_addr()), inet_server_port(), SUM(revenue), SUM(orders) "
            "FROM public.datus_nightly_bi_sales"
        )
        host, port, revenue, orders = cur.fetchone()
    assert host and port and revenue is not None and orders is not None
    config = load_agent_config(config=str(TEST_CONF_DIR / "agent.yml"), datasource="superset", reload=True, yes=True)
    adapter = _create_adapter(
        BootstrapBiPicker(config, Console()),
        config,
        {"platform": "superset", "dashboard_url": url, "api_base_url": url},
    )
    label = uuid4().hex[:10]
    db_name = f"nightly_bootstrap_{label}"
    title = f"Revenue Bootstrap {label}"
    with ExitStack() as cleanup:
        cleanup.callback(adapter.close)
        db = adapter.register_database(
            db_name, f"postgresql+psycopg2://superset:superset@{host}:{port}/superset_examples"
        )
        db_id = db.get("id") or _find_superset_database_id(adapter, db_name)
        assert int(db_id) > 0
        cleanup.callback(adapter._request_json, "DELETE", f"database/{db_id}")
        dataset = adapter.create_dataset(
            DatasetSpec(name="datus_nightly_bi_sales", database_id=db_id, db_schema="public")
        )
        cleanup.callback(adapter._request_json, "DELETE", f"dataset/{dataset.id}")
        dashboard = adapter.create_dashboard(DashboardSpec(title=title))
        cleanup.callback(adapter.delete_dashboard, dashboard.id)
        chart = adapter.create_chart(
            ChartSpec(
                chart_type="table",
                title="Revenue by region",
                dataset_id=dataset.id,
                metrics=["SUM(revenue)"],
                dimensions=["region"],
            )
        )
        cleanup.callback(adapter.delete_chart, chart.id)
        adapter.add_chart_to_dashboard(dashboard.id, chart.id)
        yield url, dashboard.id, title, host, port, revenue, orders


def _publish_order_metric(config, subject_path: list[str]) -> str:
    """Publish a second metric after bootstrap, independently of the dashboard and the LLM."""
    from datus.storage.semantic_model.semantic_model_init import sync_semantic_yaml_tree

    metric_name = "nightly_order_volume"
    artifact = config.path_manager.semantic_model_path(config.current_datasource) / "order_volume.yml"
    model = {
        "version": "0.2.0.dev0",
        "name": "order_volume",
        "datasets": [
            {
                "name": "order_activity",
                "source": "public.datus_nightly_bi_sales",
                "fields": [
                    {"name": "orders", "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "orders"}]}}
                ],
            }
        ],
        "metrics": [
            {
                "name": metric_name,
                "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "SUM(order_activity.orders)"}]},
                "custom_extensions": [{"vendor_name": "DATUS", "data": json.dumps({"subject_path": subject_path})}],
            }
        ],
    }
    artifact.write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")
    synced, message, count = sync_semantic_yaml_tree(config, str(artifact))
    assert synced and count == 1, message
    return metric_name


def _query_metric_total(semantic, name: str) -> float:
    from datus.utils.query_result_text import parse_query_result_text

    result = semantic.query_metrics(metrics=[name])
    assert result.success == 1, result.error
    cached = semantic.get_cached_query_metrics_result(parse_query_result_text(result.result).result_id)
    rows = list(csv.DictReader(io.StringIO(cached["csv"])))
    assert len(rows) == 1
    return float(rows[0][name])


@pytest.mark.nightly
@pytest.mark.product_e2e
@pytest.mark.timeout(1200)
def test_bootstrap_bi_shortcut_persists_queryable_agent_pair(
    superset_plugin_source,
    managed_plugin_runtime,
    revenue_dashboard,
    tmp_path,
    monkeypatch,
):
    """Drive the documented REPL shortcut, then open its saved agent scopes in a fresh config."""
    from datus.agent.node.node_factory import create_interactive_node
    from datus.storage.metric import MetricRAG
    from datus.storage.reference_sql import ReferenceSqlRAG
    from datus.tools.func_tool.semantic_tools import SemanticTools
    from datus.utils.reference_paths import split_metric_scope_reference, split_reference_path

    assert os.environ.get("DEEPSEEK_API_KEY"), "Confirmed bootstrap requires the live DeepSeek provider"
    url, dashboard_id, title, host, port, expected_revenue, expected_orders = revenue_dashboard
    managed_plugin_runtime.install(superset_plugin_source)
    home = managed_plugin_runtime.home / ".datus"
    workspace = tmp_path / "workspace"
    config_file = workspace / "conf" / "agent.yml"
    config_file.parent.mkdir(parents=True)
    document = _llm_agent_document(home, workspace, url)
    document["agent"]["services"]["datasources"]["superset"].update(host=host, port=str(port))
    config_file.write_text(yaml.safe_dump(document, sort_keys=False))
    override = workspace / ".datus" / "config.yml"
    override.parent.mkdir()
    override.write_text(yaml.safe_dump({"target": document["agent"]["target"], "default_datasource": "superset"}))
    # Agent-invoked plugin commands use the same managed CLI and isolated store.
    monkeypatch.setenv("PATH", f"{managed_plugin_runtime.datus_executable.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("DATUS_TUI", "0")
    managed_plugin_runtime.run(
        "--config",
        str(config_file),
        "--datasource",
        "superset",
        "--permission-mode",
        "dangerous",
        cwd=workspace,
        timeout=1150,
        stdin=(
            f"/bootstrap-bi Use Superset profile local, dashboard ID {dashboard_id} ({title}), "
            "and its only chart. Confirmed: run now through export, index its reference SQL, "
            "create its total revenue metric and persist both dashboard subagents in this writable project. "
            "Use the installed plugin for read-only connection evidence and do not build a visual dashboard.\n"
        ),
    )
    monkeypatch.chdir(workspace)
    saved = load_agent_config(config=str(config_file), datasource="superset", reload=True, force=True, yes=True)
    name = build_sub_agent_name("superset", title)
    pair = yaml.safe_load(config_file.read_text())["agent"]["agentic_nodes"]
    expected = {name, f"{name}_attribution"}
    assert expected <= pair.keys(), (
        f"Missing dashboard nodes {sorted(expected - pair.keys())}; "
        f"created nodes: {sorted(pair.keys() - document['agent']['agentic_nodes'].keys())}; "
        f"export manifests: {len(list((workspace / 'reference_sql').rglob('manifest.json')))}; "
        f"semantic models: {len(list((workspace / 'subject' / 'semantic_models').rglob('*.yml')))}"
    )
    assert pair[name]["node_class"] == "gen_sql"
    assert pair[f"{name}_attribution"]["node_class"] == "gen_visual_report"
    scope = pair[name]["scoped_context"]
    assert scope == pair[f"{name}_attribution"]["scoped_context"]
    assert scope["datasource"] == "superset"
    assert "datus_nightly_bi_sales" in scope["tables"]
    exported = list((workspace / "reference_sql").rglob("manifest.json"))
    assert len(exported) == 1
    manifest = json.loads(exported[0].read_text())
    assert int(manifest["dashboard"]["id"]) == int(dashboard_id)
    assert manifest["summary"] == {"total": 1, "succeeded": 1, "failed": 0}
    query = manifest["queries"][0]
    sql = (exported[0].parent / query["file"]).read_bytes()
    assert hashlib.sha256(sql).hexdigest() == query["sha256"]

    reference = ReferenceSqlRAG(saved, sub_agent_name=name)
    sql_path = split_reference_path(scope["sqls"])
    assert len(sql_path) >= 2
    entries = reference.search_all_reference_sql()
    visible_paths = [[*row["subject_path"], row["name"]] for row in entries]
    assert visible_paths == [sql_path], (
        f"Saved SQL scope {scope['sqls']!r} exposes {visible_paths!r}. "
        f"Indexed SQL paths: {[(r['subject_path'], r['name']) for r in ReferenceSqlRAG(saved).search_all_reference_sql()]}"
    )
    assert "datus_nightly_bi_sales" in entries[0]["sql"].lower()
    metric_path = split_metric_scope_reference(scope["metrics"])
    assert len(metric_path) >= 2
    # A directory with the selected metric's name must never grant its children to either agent.
    other_name = _publish_order_metric(saved, subject_path=metric_path)
    all_metrics = MetricRAG(saved).search_all_metrics()
    assert [*metric_path, other_name] in [[*row["subject_path"], row["name"]] for row in all_metrics]
    assert _query_metric_total(SemanticTools(saved), other_name) == pytest.approx(float(expected_orders))

    for node_name in (name, f"{name}_attribution"):
        metrics = MetricRAG(saved, sub_agent_name=node_name).search_all_metrics()
        assert [[*row["subject_path"], row["name"]] for row in metrics] == [metric_path], node_name

    attribution = create_interactive_node(f"{name}_attribution", saved).semantic_tools
    assert _query_metric_total(attribution, metric_path[-1]) == pytest.approx(float(expected_revenue))
    denied = attribution.query_metrics(metrics=[other_name])
    assert denied.success == 0
    assert "outside this agent's configured metric scope" in denied.error
