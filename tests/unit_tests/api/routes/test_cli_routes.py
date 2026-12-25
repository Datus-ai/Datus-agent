"""Exercise SQL reads through the HTTP route and a shared SQLite service."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from datus.api.auth.context import AppContext
from datus.api.deps import get_datus_service
from datus.api.routes.cli_routes import router
from datus.api.services.cli_service import CLIService


@pytest.fixture
def sql_client(real_agent_config):
    config = real_agent_config
    source = config.current_datasource
    config.harden_sql_read_only()
    config.agentic_nodes = {
        name: {"scoped_context": {"datasource": source, "tables_by_datasource": {source: table}}}
        for name, table in (("schools_reader", "schools"), ("scores_reader", "satscores"))
    }
    config.services.datasources["other"] = config.services.datasources[source]
    config.agentic_nodes["legacy"] = {"scoped_context": {"datasource": source, "tables": "schools"}}
    config.agentic_nodes["unrestricted"] = {"tools": "db_tools.execute_sql"}
    service = SimpleNamespace(cli=CLIService(config), has_sub_agent=config.agentic_nodes.__contains__)

    def authenticate(request: Request):
        request.state.app_context = AppContext(sub_agent_name=request.headers.get("x-test-subagent"))
        return service

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_datus_service] = authenticate
    try:
        with TestClient(app) as client:
            yield client
    finally:
        service.cli.close()


def _read(client, name, datasource=None):
    headers = {"x-test-subagent": name} if name else {}
    return client.post(
        "/api/v1/sql/execute",
        headers=headers,
        json={"sql_query": "SELECT COUNT(*) FROM schools", "datasource": datasource},
    )


def test_sql_reads_use_the_current_requests_scope(sql_client):
    assert _read(sql_client, None).json()["success"]
    assert _read(sql_client, "schools_reader").json()["success"]
    denied = _read(sql_client, "scores_reader").json()
    assert not denied["success"]
    assert "outside scoped context" in denied["errorMessage"]
    assert _read(sql_client, "unknown").status_code == 400
    assert _read(sql_client, "schools_reader").json()["success"]


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM schools JOIN satscores ON 1=0",
        "SELECT * FROM schools WHERE EXISTS (SELECT 1 FROM satscores)",
        "WITH counts AS (SELECT COUNT(*) FROM satscores) SELECT * FROM counts",
    ],
)
def test_sql_reads_check_every_referenced_table(sql_client, query):
    response = sql_client.post(
        "/api/v1/sql/execute", headers={"x-test-subagent": "schools_reader"}, json={"sql_query": query}
    )
    result = response.json()
    assert not result["success"]
    assert "outside scoped context" in result["errorMessage"]
    assert "satscores" in result["errorMessage"]


@pytest.mark.parametrize("name", ["legacy", "schools_reader"])
def test_direct_sql_honors_datasource_membership(sql_client, name):
    assert _read(sql_client, name).json()["success"]
    assert _read(sql_client, "unrestricted", "other").json()["success"]
    denied = _read(sql_client, name, "other").json()
    assert not denied["success"]
    assert "outside the scoped context" in denied["errorMessage"]
    assert denied.get("data") is None


def test_direct_sql_does_not_open_metadata_readers(sql_client, monkeypatch):
    from datus.tools.func_tool import database

    opened = []

    def unavailable(*args, **kwargs):
        opened.append(True)
        raise RuntimeError("metadata storage offline")

    for factory in ("create_metadata_rag", "SchemaWithValueRAG", "SemanticDatasetRAG"):
        monkeypatch.setattr(database, factory, unavailable)

    assert _read(sql_client, "schools_reader").json()["success"]
    denied = _read(sql_client, "scores_reader").json()
    assert not denied["success"]
    assert "outside scoped context" in denied["errorMessage"]
    assert _read(sql_client, None).json()["success"]
    assert not opened
