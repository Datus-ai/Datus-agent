import argparse
import csv
import io
import os
import secrets
import socket
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
import yaml
from httpx import ASGITransport, AsyncClient

from datus.api.legacy_models import FeedbackResponse, RunWorkflowResponse
from datus.api.service import DatusAPIService, create_app


def _get_service_module():
    """Get the actual service module via sys.modules to avoid name shadowing."""
    return sys.modules["datus.api.service"]


@pytest.fixture
def agent_args():
    return argparse.Namespace(
        datasource="bird_school",
        config="tests/conf/agent.yml",
        max_steps=20,
        workflow="fixed",
        load_cp=None,
        debug=False,
    )


@pytest.fixture
def app(agent_args):
    application = create_app(agent_args)
    application.state.api_token = secrets.token_urlsafe(32)
    return application


@pytest_asyncio.fixture
async def api_client(app, agent_args):
    """Create API client with service initialized (mocked)."""
    svc_mod = _get_service_module()

    # Manually set the global service to avoid lifespan/real DB/LLM init
    mock_service = DatusAPIService(agent_args)
    original_service = svc_mod.service
    svc_mod.service = mock_service
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://127.0.0.1",
            headers={"X-Datus-API-Token": app.state.api_token},
        ) as client:
            yield client
    finally:
        svc_mod.service = original_service


@pytest_asyncio.fixture
async def auth_token(api_client):
    """Get a valid auth token using default credentials."""
    resp = await api_client.post(
        "/auth/token",
        data={
            "client_id": "datus_client",
            "client_secret": "datus_secret_key",
            "grant_type": "client_credentials",
        },
    )
    return resp.json()["access_token"]


@pytest_asyncio.fixture
async def authenticated_client(api_client, auth_token):
    """Add workflow JWT credentials to the token-authenticated API client."""
    api_client.headers["Authorization"] = f"Bearer {auth_token}"
    return api_client


@pytest.mark.acceptance
class TestAPI:
    """N8: Agent API tests."""

    @pytest.mark.asyncio
    async def test_health_check(self, api_client):
        """N8-01: GET /health returns DB and LLM status."""
        resp = await api_client.get("/health")
        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
        data = resp.json()
        assert "status" in data, "Response should contain 'status' field"
        assert "database_status" in data, "Response should contain 'database_status' field"
        assert "llm_status" in data, "Response should contain 'llm_status' field"
        assert "version" in data, "Response should contain 'version' field"

    @pytest.mark.asyncio
    async def test_auth_token_flow(self, api_client):
        """N8-02: POST /auth/token returns JWT."""
        resp = await api_client.post(
            "/auth/token",
            data={
                "client_id": "datus_client",
                "client_secret": "datus_secret_key",
                "grant_type": "client_credentials",
            },
        )
        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
        data = resp.json()
        assert "access_token" in data, "Response should contain 'access_token'"
        assert data["token_type"] == "Bearer", "Token type should be 'Bearer'"
        assert data["expires_in"] > 0, "Token expiry should be positive"

    @pytest.mark.asyncio
    async def test_auth_invalid_credentials(self, api_client):
        """N8-02b: Invalid credentials should fail."""
        resp = await api_client.post(
            "/auth/token",
            data={
                "client_id": "wrong",
                "client_secret": "wrong",
                "grant_type": "client_credentials",
            },
        )
        assert resp.status_code == 401, f"Expected 401 for invalid credentials, got {resp.status_code}"

    @pytest.mark.asyncio
    async def test_auth_invalid_grant_type(self, api_client):
        """N8-02c: Invalid grant_type should fail."""
        resp = await api_client.post(
            "/auth/token",
            data={
                "client_id": "datus_client",
                "client_secret": "datus_secret_key",
                "grant_type": "password",
            },
        )
        assert resp.status_code == 400, f"Expected 400 for invalid grant_type, got {resp.status_code}"

    @pytest.mark.asyncio
    async def test_sync_workflow(self, authenticated_client):
        """N8-03: POST /workflows/run mode=sync executes workflow."""
        with patch.object(DatusAPIService, "run_workflow") as mock_run:
            mock_run.return_value = RunWorkflowResponse(
                task_id="test_task_1",
                status="completed",
                workflow="nl2sql",
                sql="SELECT * FROM schools",
                result=[{"id": 1}],
                metadata={},
                error=None,
                execution_time=1.5,
            )
            resp = await authenticated_client.post(
                "/workflows/run",
                json={
                    "workflow": "nl2sql",
                    "datasource": "bird_school",
                    "task": "List all schools",
                    "mode": "sync",
                },
            )
        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
        data = resp.json()
        assert data.get("task_id") == "test_task_1", "Response should contain correct task_id"
        assert data.get("status") == "completed", "Workflow should report completed status"
        assert data.get("sql") == "SELECT * FROM schools", "Response should contain generated SQL"

    @pytest.mark.asyncio
    async def test_async_workflow_requires_sse_header(self, authenticated_client):
        """N8-04: Async mode without SSE header should fail."""
        resp = await authenticated_client.post(
            "/workflows/run",
            json={
                "workflow": "nl2sql",
                "datasource": "bird_school",
                "task": "List all schools",
                "mode": "async",
            },
        )
        assert resp.status_code == 400
        assert "event-stream" in resp.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_stream_workflow(self, authenticated_client):
        """N8-05: Async mode with SSE accept header returns event stream."""
        with patch.object(DatusAPIService, "run_workflow_stream") as mock_stream:
            from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus

            async def mock_gen(*args, **kwargs):
                yield ActionHistory(
                    action_id="workflow_completion",
                    role=ActionRole.WORKFLOW,
                    messages="Done",
                    action_type="workflow_completion",
                    input={},
                    status=ActionStatus.SUCCESS,
                    output={},
                )

            mock_stream.return_value = mock_gen()
            resp = await authenticated_client.post(
                "/workflows/run",
                json={
                    "workflow": "nl2sql",
                    "datasource": "bird_school",
                    "task": "List all schools",
                    "mode": "async",
                },
                headers={"Accept": "text/event-stream"},
            )
        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
        assert "text/event-stream" in resp.headers.get("content-type", ""), (
            "Response should have text/event-stream content type"
        )

    @pytest.mark.asyncio
    async def test_feedback(self, authenticated_client):
        """N8-06: POST /workflows/feedback records feedback."""
        with patch.object(DatusAPIService, "record_feedback") as mock_feedback:
            mock_feedback.return_value = FeedbackResponse(
                task_id="test_task_1",
                acknowledged=True,
                recorded_at="2025-01-01T00:00:00Z",
            )
            resp = await authenticated_client.post(
                "/workflows/feedback",
                json={
                    "task_id": "test_task_1",
                    "status": "success",
                },
            )
        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
        data = resp.json()
        assert data.get("task_id") == "test_task_1", "Response should contain correct task_id"
        assert data.get("acknowledged") is True, "Response should confirm acknowledgement"
        assert "recorded_at" in data, "Response should contain recorded_at timestamp"

    @pytest.mark.asyncio
    async def test_unauthenticated_request(self, api_client):
        """N8-08: Unauthenticated request should fail."""
        resp = await api_client.post(
            "/workflows/run",
            json={
                "workflow": "nl2sql",
                "datasource": "bird_school",
                "task": "List all schools",
            },
        )
        assert resp.status_code in (
            401,
            403,
        ), f"Expected 401 or 403 for unauthenticated request, got {resp.status_code}"

    @pytest.mark.asyncio
    async def test_root_endpoint(self, api_client):
        """Test root endpoint returns API info."""
        resp = await api_client.get("/")
        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
        data = resp.json()
        assert "version" in data, "Root endpoint should contain 'version'"


@contextmanager
def live_workflow_server(workspace: Path):
    """Launch the production API entry point against a fresh writable project."""
    assert os.getenv("DEEPSEEK_API_KEY"), "Live HTTP workflows require DEEPSEEK_API_KEY"
    database = workspace / "sales.sqlite"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE orders (region TEXT, amount INTEGER)")
        db.executemany("INSERT INTO orders VALUES (?, ?)", [("East", 109), ("West", 300), ("East", 67)])
    config = workspace / "conf" / "agent.yml"
    config.parent.mkdir()
    config.write_text(
        yaml.safe_dump(
            {
                "agent": {
                    "home": str(workspace / ".datus"),
                    "project_root": str(workspace),
                    "project_name": "rest_sales",
                    "target": "deepseek",
                    "models": {
                        "deepseek": {
                            "type": "deepseek",
                            "model": "${CI_DEEPSEEK_MODEL_NAME:-deepseek-v4-flash}",
                            "api_key": "${DEEPSEEK_API_KEY}",
                        }
                    },
                    "nodes": {"chat": {"model": "deepseek"}},
                    "agentic_nodes": {
                        "gen_sql": {"model": "deepseek", "system_prompt": "gen_sql", "tools": "db_tools.*"}
                    },
                    "services": {"datasources": {"sales": {"type": "sqlite", "uri": str(database), "default": True}}},
                }
            }
        ),
        encoding="utf-8",
    )
    with configured_api_server(workspace, config, "sales") as client:
        yield client, database


@contextmanager
def configured_api_server(workspace: Path, config: Path, datasource: str):
    """Run this checkout's API using the supplied project and its managed plugin store."""
    with socket.socket() as candidate:
        candidate.bind(("127.0.0.1", 0))
        port = candidate.getsockname()[1]
    log = workspace / "api.log"
    api_token = secrets.token_urlsafe(32)
    with (
        log.open("w") as output,
        httpx.Client(
            base_url=f"http://127.0.0.1:{port}", headers={"X-Datus-API-Token": api_token}, timeout=240
        ) as client,
    ):
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "datus.api.main",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--config",
                str(config),
                "--datasource",
                datasource,
                "--no-interactive",
                "--workflow",
                "gen_sql_agentic",
            ],
            cwd=workspace,
            env={
                **os.environ,
                "DATUS_API_TOKEN": api_token,
                "HOME": str(workspace),
                "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
            },
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 50
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    if client.head("/api/v1/auth", timeout=2).status_code == 204:
                        break
                except httpx.ConnectError:
                    pass
                time.sleep(0.25)
            else:
                pytest.fail(f"Live API failed to start (exit={process.poll()}); see {log}")
            yield client
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


@pytest.mark.nightly
@pytest.mark.product_e2e
@pytest.mark.timeout(600)
def test_workflow_http_result_matches_source(tmp_path):
    """Clients can run gen_sql -> execute_sql -> output synchronously and via SSE."""
    from tests.integration.api.test_api_chat import parse_sse_body

    with live_workflow_server(tmp_path) as (client, database):
        auth = client.post(
            "/auth/token",
            data={
                "client_id": "datus_client",
                "client_secret": "datus_secret_key",
                "grant_type": "client_credentials",
            },
        )
        auth.raise_for_status()
        client.headers["Authorization"] = f"Bearer {auth.json()['access_token']}"
        with sqlite3.connect(database) as db:
            db.execute("PRAGMA query_only=ON")
            expected = db.execute("SELECT SUM(amount) FROM orders WHERE region='East'").fetchone()[0]
            for mode in ("async", "sync"):
                response = client.post(
                    "/workflows/run",
                    headers={"Accept": "text/event-stream" if mode == "async" else "application/json"},
                    json={
                        "workflow": "gen_sql_agentic",
                        "datasource": "sales",
                        "database_name": "sales",
                        "task": (
                            "Return the sum of East region order amounts as one row with one column. "
                            "Use SUM(amount) AS total so the result column is named total. "
                            "Verify the SQL and include it in your answer."
                        ),
                        "mode": mode,
                        "task_id": uuid4().hex,
                    },
                )
                response.raise_for_status()
                if mode == "async":
                    events = parse_sse_body(response.text)
                    assert not any(event["event"] == "error" for event in events), events
                    assert events[-1]["event"] == "done", events
                    (output,) = [event["data"] for event in events if event["event"] == "output_ready"]
                    sql = output["sql_query"]
                    rows = list(csv.DictReader(io.StringIO(output["sql_result"])))
                else:
                    result = response.json()
                    assert result["status"] == "completed", result
                    sql, rows = result["sql"], result["result"]
                executed = db.execute(sql)
                assert executed.fetchall() == [(expected,)]
                assert executed.description[0][0] == "total"
                assert rows == [{"total": str(expected)}], rows
