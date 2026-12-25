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


def test_sql_reads_use_the_current_requests_scope(sql_client):
    def run(name):
        headers = {"x-test-subagent": name} if name else {}
        return sql_client.post(
            "/api/v1/sql/execute", headers=headers, json={"sql_query": "SELECT COUNT(*) FROM schools"}
        )

    assert run(None).json()["success"]
    assert run("schools_reader").json()["success"]
    denied = run("scores_reader").json()
    assert not denied["success"]
    assert "outside scoped context" in denied["errorMessage"]
    assert run("unknown").status_code == 400
    assert run("schools_reader").json()["success"]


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
