# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
End-to-End Integration Tests for Datus MCP Server

Tests the full MCP protocol stack by starting real servers and connecting
with MCP SDK clients. Covers:
  - Static mode with HTTP Streamable transport
  - Static mode with SSE transport
  - Static mode with stdio transport
  - Dynamic mode with HTTP Streamable transport (multi-datasource)
  - Dynamic mode with SSE transport (multi-datasource)

Datasources tested:
  - ssb_sqlite: SQLite database with SSB benchmark tables
  - duckdb: DuckDB database with demo tables
"""

import asyncio
import json
import os
import socket
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import duckdb
import httpx
import pytest
import pytest_asyncio
import uvicorn
import yaml
from mcp import ClientSession
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters
from mcp.client.streamable_http import streamablehttp_client
from sse_starlette.sse import AppStatus

from datus.mcp_server import DatusMCPServer, _standalone_mcp_app, create_dynamic_app, create_server
from datus.tools.registry.dosi_catalog import DOSI_MCP_GROUPS, dosi_tool_names, dosi_tools
from datus.utils.loggings import get_logger
from tests.helpers.mcp_stdio import StdioTestServer

logger = get_logger(__name__)

CONFIG_PATH = str(Path(__file__).resolve().parents[3] / "tests" / "conf" / "agent.yml")

# Expected tool names for assertion reuse
STATIC_EXPECTED_TOOLS = {
    "list_tables",
    "describe_table",
    "execute_sql",
    "list_databases",
    "list_subject_tree",
}
DYNAMIC_EXPECTED_TOOLS = {"list_tables", "describe_table", "execute_sql"}
# The semantic tools are the Dosi engine's: those that answer from metrics, and its check of a model.
ENGINE_TOOLS = set(dosi_tool_names(DOSI_MCP_GROUPS)) - {"select_records"}


# =============================================================================
# Helpers
# =============================================================================


def find_free_port() -> int:
    """Find an available TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def start_uvicorn(app, port: int) -> tuple:
    """Start a uvicorn server in a background asyncio task.

    Returns (server, task) tuple. The server is ready to accept connections
    when this function returns.

    Uses timeout_graceful_shutdown=5 so that uvicorn's shutdown() does not
    wait indefinitely for lingering HTTP connections/tasks before triggering
    ASGI lifespan shutdown (which cancels StreamableHTTPSessionManager tasks).
    Without this, shutdown() step 2 (_wait_tasks_to_complete) deadlocks with
    step 3 (lifespan.shutdown) — connections can only close after the session
    manager cancels them, but the session manager only runs during lifespan exit.
    """
    # sse-starlette stores exit state in process-global AppStatus objects. When
    # pytest-asyncio creates a fresh event loop per test, reusing that global
    # event leaks the previous loop into the next server instance and triggers
    # "Event ... is bound to a different event loop" on the second test.
    AppStatus.should_exit = False
    AppStatus.should_exit_event = None

    config = uvicorn.Config(
        app=app,
        host="127.0.0.1",  # audit-noqa: hardcoded_localhost (in-process server on an ephemeral port)
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=5,
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    # Wait for server to start accepting connections
    for _ in range(200):  # up to 10 seconds
        if server.started:
            break
        await asyncio.sleep(0.05)
    if not server.started:
        raise RuntimeError(f"uvicorn server failed to start on port {port}")
    return server, task


async def stop_uvicorn(uvi_server, task, timeout: float = 10.0):
    """Gracefully stop a uvicorn server with timeout and forced cancellation.

    Sets should_exit, then awaits the server task with a timeout.
    Even with timeout_graceful_shutdown configured in uvicorn, we keep this
    as a safety net — if lifespan shutdown itself hangs, we force-cancel the
    entire task to prevent the fixture from blocking indefinitely.
    """
    uvi_server.should_exit = True
    try:
        await asyncio.wait_for(task, timeout=timeout)
    except asyncio.TimeoutError:
        logger.warning("uvicorn task did not finish within %.1fs, force-cancelling", timeout)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    finally:
        AppStatus.should_exit = False
        AppStatus.should_exit_event = None
        await drain_sse_shutdown_watchers()


async def drain_sse_shutdown_watchers():
    """Cancel sse-starlette process-global shutdown watchers before loop teardown."""
    current_task = asyncio.current_task()
    watchers = []
    for task in asyncio.all_tasks():
        if task is current_task or task.done():
            continue
        qualname = getattr(task.get_coro(), "__qualname__", "")
        if qualname.endswith("_shutdown_watcher"):
            watchers.append(task)

    if not watchers:
        return

    for task in watchers:
        task.cancel()
    await asyncio.gather(*watchers, return_exceptions=True)


@asynccontextmanager
async def mcp_http_session(url: str):
    """Context manager that yields an initialized MCP ClientSession over HTTP Streamable."""
    async with streamablehttp_client(url=url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


@asynccontextmanager
async def mcp_sse_session(url: str, headers: dict[str, str] | None = None):
    """Context manager that yields an initialized MCP ClientSession over SSE."""
    async with sse_client(url=url, headers=headers) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["http", "sse"])
async def test_standalone_loopback_development_connects_without_authorization(transport, monkeypatch):
    monkeypatch.delenv("DATUS_MCP_TOKEN", raising=False)
    port = find_free_port()
    host = "127.0.0.1"  # audit-noqa: hardcoded_localhost (loopback is part of the local-dev contract)
    app = create_dynamic_app(config_path=CONFIG_PATH, transport=transport)
    server, task = await start_uvicorn(_standalone_mcp_app(app, host, local_dev=True), port)
    connect, path = (mcp_http_session, "mcp") if transport == "http" else (mcp_sse_session, "sse")
    try:
        async with asyncio.timeout(10), connect(f"http://{host}:{port}/{path}/ssb_sqlite") as session:
            tools = await session.list_tools()
            assert DYNAMIC_EXPECTED_TOOLS <= {tool.name for tool in tools.tools}
    finally:
        await stop_uvicorn(server, task)


@pytest.mark.asyncio
async def test_standalone_sse_requires_bearer_on_message_endpoint(monkeypatch):
    token = "test-mcp-token"
    monkeypatch.setenv("DATUS_MCP_TOKEN", token)
    auth = {"Authorization": f"Bearer {token}"}
    port = find_free_port()
    host = "127.0.0.1"  # audit-noqa: hardcoded_localhost (in-process server on an ephemeral port)
    base_url = f"http://{host}:{port}"
    sse_path = "/sse/ssb_sqlite"
    app = create_dynamic_app(config_path=CONFIG_PATH, transport="sse")
    server, task = await start_uvicorn(_standalone_mcp_app(app, host, local_dev=False), port)
    try:
        async with asyncio.timeout(10), httpx.AsyncClient(base_url=base_url) as client:
            # Discover the live message endpoint from the authenticated stream.
            async with client.stream("GET", sse_path, headers=auth) as stream:
                stream.raise_for_status()
                lines = stream.aiter_lines()
                assert await anext(lines) == "event: endpoint"
                data = await anext(lines)
                assert data.startswith("data: ")
                message_path = data.removeprefix("data: ")
                for headers in ({}, {"Authorization": "Bearer incorrect"}):
                    response = await client.post(message_path, headers=headers)
                    assert response.status_code == 401
                    assert response.headers["WWW-Authenticate"] == "Bearer"

        # SDK initialization and tool listing both send authenticated follow-up POSTs.
        async with asyncio.timeout(10), mcp_sse_session(base_url + sse_path, headers=auth) as session:
            tools = await session.list_tools()
            assert DYNAMIC_EXPECTED_TOOLS <= {tool.name for tool in tools.tools}
    finally:
        await stop_uvicorn(server, task)


def parse_tool_result(result) -> dict:
    """Parse a CallToolResult into a dict with success/error/result keys."""
    assert not result.isError, f"Tool call returned error: {result}"
    assert result.content[0].type == "text"
    data = json.loads(result.content[0].text)
    return data


# =============================================================================
# Static Mode Base Class
# =============================================================================


class StaticModeTestBase:
    """Base test class for static-mode MCP server tests across transports.

    Subclasses must implement ``_session()`` returning an async context manager
    that yields an initialized ``ClientSession``.
    """

    def _session(self):
        """Return an async context manager yielding an initialized ClientSession."""
        raise NotImplementedError

    async def test_list_tools(self):
        """Verify that expected tools are registered and discoverable."""
        async with self._session() as session:
            result = await session.list_tools()
            tool_names = {t.name for t in result.tools}
            for expected in STATIC_EXPECTED_TOOLS:
                assert expected in tool_names, f"Missing expected tool: {expected}"

    async def test_catalog_pagination_preserves_legacy_calls_and_continuation(self):
        """Exercise optional pagination through the actual MCP client/server stack."""
        async with self._session() as session:
            legacy = parse_tool_result(await session.call_tool("list_tables", {}))
            assert legacy["success"] == 1, legacy
            assert isinstance(legacy["result"], list)
            assert len(legacy["result"]) > 2
            table_names = {table["qualified_name"].split(".")[-1].lower() for table in legacy["result"]}
            assert {"lineorder", "customer"} <= table_names
            first = parse_tool_result(await session.call_tool("list_tables", {"page_size": 2}))
            assert first["success"] == 1, first
            page = first["result"]
            assert len(page["items"]) == 2
            assert page["total"] == len(legacy["result"])
            assert page["has_more"] is True
            items = list(page["items"])
            snapshot_id = page["extra"]["snapshot_id"]
            while page["has_more"]:
                assert page["extra"]["next_offset"] == len(items)
                result = parse_tool_result(
                    await session.call_tool(
                        "list_tables",
                        {"snapshot_id": snapshot_id, "offset": page["extra"]["next_offset"], "page_size": 2},
                    )
                )
                assert result["success"] == 1, result
                page = result["result"]
                assert page["extra"]["snapshot_id"] == snapshot_id
                assert 0 < len(page["items"]) <= 2
                items.extend(page["items"])
            assert sorted(items, key=lambda item: item["qualified_name"]) == sorted(
                legacy["result"], key=lambda item: item["qualified_name"]
            )
            assert page["extra"]["next_offset"] is None

    async def test_describe_table(self):
        """Verify describe_table returns column information for the customer table."""
        async with self._session() as session:
            result = await session.call_tool("describe_table", {"table_name": "customer"})
            data = parse_tool_result(result)
            assert data["success"] == 1, f"describe_table failed: {data.get('error')}"
            assert "c_custkey" in {col["name"] for col in data["result"]["columns"]}

    async def test_read_query(self):
        """Verify execute_sql executes SQL and returns results."""
        async with self._session() as session:
            result = await session.call_tool("execute_sql", {"sql": "SELECT COUNT(*) AS cnt FROM customer"})
            data = parse_tool_result(result)
            assert data["success"] == 1, f"execute_sql failed: {data.get('error')}"
            assert data["result"]["original_columns"] == ["cnt"]

    async def test_list_databases(self):
        """Verify list_databases returns database info."""
        async with self._session() as session:
            result = await session.call_tool("list_databases", {})
            data = parse_tool_result(result)
            assert data["success"] == 1, f"list_databases failed: {data.get('error')}"

    async def test_list_subject_tree(self):
        """Verify list_subject_tree is callable and does not error."""
        async with self._session() as session:
            result = await session.call_tool("list_subject_tree", {})
            data = parse_tool_result(result)
            assert data["success"] == 1, f"list_subject_tree failed: {data.get('error')}"
            assert isinstance(data["result"], dict)


# =============================================================================
# Dynamic Mode Base Class
# =============================================================================


class DynamicModeTestBase:
    """Base test class for dynamic-mode MCP server tests across transports.

    Subclasses must implement ``_ssb_session()`` and ``_duckdb_session()``
    returning async context managers that yield initialized ``ClientSession``s.
    """

    def _ssb_session(self):
        """Return an async context manager for the ssb_sqlite datasource."""
        raise NotImplementedError

    def _duckdb_session(self):
        """Return an async context manager for the duckdb datasource."""
        raise NotImplementedError

    async def test_list_tools_ssb(self):
        """Verify tools are discoverable on ssb_sqlite datasource."""
        async with self._ssb_session() as session:
            result = await session.list_tools()
            tool_names = {t.name for t in result.tools}
            for expected in DYNAMIC_EXPECTED_TOOLS:
                assert expected in tool_names, f"Missing expected tool: {expected}"

    async def test_list_tools_duckdb(self):
        """Verify tools are discoverable on duckdb datasource."""
        async with self._duckdb_session() as session:
            result = await session.list_tools()
            tool_names = {t.name for t in result.tools}
            for expected in DYNAMIC_EXPECTED_TOOLS:
                assert expected in tool_names, f"Missing expected tool: {expected}"
            assert tool_names & set(dosi_tools()) == ENGINE_TOOLS
            engine = dosi_tools()["query_metrics"]
            offered = next(tool for tool in result.tools if tool.name == "query_metrics")
            assert (offered.description, offered.inputSchema) == (engine.description, engine.input_schema)
            assert {"metrics", "group_by", "where_sql"} <= offered.inputSchema["properties"].keys()
            schemas = {tool.name: tool.inputSchema for tool in result.tools if tool.name in ENGINE_TOOLS}
            assert schemas == {name: dosi_tools()[name].input_schema for name in ENGINE_TOOLS}

    async def test_describe_table_ssb(self):
        """Verify describe_table on ssb_sqlite returns column info."""
        async with self._ssb_session() as session:
            result = await session.call_tool("describe_table", {"table_name": "supplier"})
            data = parse_tool_result(result)
            assert data["success"] == 1, f"describe_table ssb failed: {data.get('error')}"
            assert "s_suppkey" in {col["name"] for col in data["result"]["columns"]}

    async def test_read_query_ssb(self):
        """Verify execute_sql on ssb_sqlite executes SQL."""
        async with self._ssb_session() as session:
            result = await session.call_tool("execute_sql", {"sql": "SELECT COUNT(*) AS cnt FROM supplier"})
            data = parse_tool_result(result)
            assert data["success"] == 1, f"execute_sql ssb failed: {data.get('error')}"
            assert data["result"]["original_columns"] == ["cnt"]

    async def test_read_query_duckdb(self):
        """Verify execute_sql on duckdb executes SQL."""
        async with self._duckdb_session() as session:
            result = await session.call_tool(
                "execute_sql", {"sql": "SELECT COUNT(*) AS cnt FROM mf_demo.mf_demo_customers"}
            )
            data = parse_tool_result(result)
            assert data["success"] == 1, f"execute_sql duckdb failed: {data.get('error')}"
            assert data["result"]["original_columns"] == ["cnt"]

    async def test_multi_datasource_isolation(self):
        """Verify that ssb_sqlite and duckdb return different table sets."""
        async with self._ssb_session() as ssb_session:
            ssb_result = await ssb_session.call_tool("list_tables", {})
            ssb_data = parse_tool_result(ssb_result)

        async with self._duckdb_session() as duck_session:
            duck_result = await duck_session.call_tool("list_tables", {})
            duck_data = parse_tool_result(duck_result)

        assert ssb_data["success"] == 1, ssb_data.get("error")
        assert duck_data["success"] == 1, duck_data.get("error")
        ssb_text = str(ssb_data["result"]).lower()
        duck_text = str(duck_data["result"]).lower()

        # SSB has lineorder, duckdb does not
        assert "lineorder" in ssb_text
        assert "customer" in ssb_text
        assert "lineorder" not in duck_text

        # DuckDB has mf_demo tables, SSB does not
        assert "mf_demo" in duck_text
        assert "mf_demo" not in ssb_text


# =============================================================================
# Static Mode: HTTP Streamable
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.nightly
class TestStaticModeHTTPStreamable(StaticModeTestBase):
    """Test DatusMCPServer in static mode using HTTP Streamable transport."""

    @pytest_asyncio.fixture(autouse=True)
    async def static_server(self):
        """Start a static-mode MCP server for ssb_sqlite datasource."""
        port = find_free_port()
        server = DatusMCPServer(datasource="ssb_sqlite", config_path=CONFIG_PATH, stateless_http=True)
        app = server.get_streamable_http_app()
        uvi_server, task = await start_uvicorn(app, port)
        self.port = port
        self.url = f"http://127.0.0.1:{port}/mcp"
        yield
        await stop_uvicorn(uvi_server, task)
        server.close()

    def _session(self):
        return mcp_http_session(self.url)


# =============================================================================
# Static Mode: SSE
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.nightly
class TestStaticModeSSE(StaticModeTestBase):
    """Test DatusMCPServer in static mode using SSE transport."""

    @pytest_asyncio.fixture(autouse=True)
    async def static_sse_server(self):
        """Start a static-mode MCP server with SSE transport for ssb_sqlite."""
        port = find_free_port()
        server = DatusMCPServer(datasource="ssb_sqlite", config_path=CONFIG_PATH)
        app = server.get_sse_app()
        uvi_server, task = await start_uvicorn(app, port)
        self.port = port
        self.url = f"http://127.0.0.1:{port}/sse"
        yield
        await stop_uvicorn(uvi_server, task)
        server.close()

    def _session(self):
        return mcp_sse_session(self.url)


# =============================================================================
# Static Mode: stdio
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.nightly
@pytest.mark.timeout(90)
class TestStaticModeStdio(StaticModeTestBase):
    """Test DatusMCPServer in static mode using stdio transport."""

    @staticmethod
    def _server_params() -> StdioServerParameters:
        """Build StdioServerParameters to launch the MCP server as a subprocess."""
        return StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "datus.mcp_server",
                "--datasource",
                "ssb_sqlite",
                "--transport",
                "stdio",
                "--config",
                CONFIG_PATH,
            ],
            env=os.environ.copy(),
        )

    @pytest_asyncio.fixture(autouse=True)
    async def verify_subprocess(self, request):
        """Keep the initialized pre-flight process alive for this test only."""
        root = Path(request.config.rootpath) / "test-results" / "mcp"
        root.mkdir(parents=True, exist_ok=True)
        diagnostics = Path(tempfile.mkdtemp(prefix=f"{request.node.name}-", dir=root))
        self._stdio_server = StdioTestServer(self._server_params(), diagnostics)
        async with self._stdio_server.running():
            yield

    def _session(self):
        return self._stdio_server.session()


# =============================================================================
# Dynamic Mode: HTTP Streamable
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.nightly
class TestDynamicModeHTTPStreamable(DynamicModeTestBase):
    """Test LightweightDynamicMCPServer with HTTP Streamable transport."""

    @pytest_asyncio.fixture(autouse=True)
    async def dynamic_http_server(self):
        """Start a dynamic-mode MCP server with HTTP transport."""
        port = find_free_port()
        app = create_dynamic_app(config_path=CONFIG_PATH, transport="http")
        uvi_server, task = await start_uvicorn(app, port)
        self.port = port
        self.ssb_url = f"http://127.0.0.1:{port}/mcp/ssb_sqlite"
        self.duckdb_url = f"http://127.0.0.1:{port}/mcp/duckdb"
        yield
        await stop_uvicorn(uvi_server, task)

    def _ssb_session(self):
        return mcp_http_session(self.ssb_url)

    def _duckdb_session(self):
        return mcp_http_session(self.duckdb_url)


# =============================================================================
# Dynamic Mode: SSE
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.nightly
class TestDynamicModeSSE(DynamicModeTestBase):
    """Test LightweightDynamicMCPServer with SSE transport."""

    @pytest_asyncio.fixture(autouse=True)
    async def dynamic_sse_server(self):
        """Start a dynamic-mode MCP server with SSE transport."""
        port = find_free_port()
        app = create_dynamic_app(config_path=CONFIG_PATH, transport="sse")
        uvi_server, task = await start_uvicorn(app, port)
        self.port = port
        self.ssb_url = f"http://127.0.0.1:{port}/sse/ssb_sqlite"
        self.duckdb_url = f"http://127.0.0.1:{port}/sse/duckdb"
        yield
        await stop_uvicorn(uvi_server, task)

    def _ssb_session(self):
        return mcp_sse_session(self.ssb_url)

    def _duckdb_session(self):
        return mcp_sse_session(self.duckdb_url)


SHOP_MODEL = """version: 0.3.0.dev0
name: shop
datasets:
  - name: orders
    source: main.orders
    fields:
      - {name: amount, expression: {sql: amount}}
      - {name: margin, expression: {sql: margin}}
metrics:
  - {name: revenue, expression: {sql: SUM(orders.amount)}}
"""


@pytest.mark.asyncio
@pytest.mark.nightly
async def test_dynamic_server_answers_from_the_metrics_of_a_model(tmp_path):
    """A query calculates with the metrics of the model and reads no other field of its tables."""
    with duckdb.connect(str(tmp_path / "shop.duckdb")) as connection:
        connection.execute("CREATE TABLE orders AS SELECT 10 AS amount, 990 AS margin UNION ALL SELECT 7, 1")
    model = tmp_path / "workspace/subject/semantic_models/shop/shop.yml"
    model.parent.mkdir(parents=True)
    model.write_text(SHOP_MODEL)
    agent = {
        "home": str(tmp_path / "home"),
        "project_root": str(tmp_path / "workspace"),
        "target": "unused",
        "models": {"unused": {"type": "openai", "model": "unused", "api_key": "unused", "base_url": "http://unused"}},
        "services": {"datasources": {"shop": {"type": "duckdb", "uri": str(tmp_path / "shop.duckdb")}}},
    }
    (tmp_path / "agent.yml").write_text(yaml.safe_dump({"agent": agent}))
    port = find_free_port()
    app = create_dynamic_app(config_path=str(tmp_path / "agent.yml"), transport="http")
    server, task = await start_uvicorn(app, port)
    try:
        async with mcp_http_session(f"http://127.0.0.1:{port}/mcp/shop") as session:

            async def query(metric):
                return parse_tool_result(await session.call_tool("query_metrics", {"metrics": [metric]}))

            assert (await query("AGG(revenue) * 2 AS doubled"))["result"].splitlines()[-1] == "34"
            refused = await query("SUM(orders.margin) AS margin")
            assert refused["success"] == 0 and refused["result"] is None
            assert refused["error"].startswith("error metric_not_allowed\n")
    finally:
        await stop_uvicorn(server, task)


# =============================================================================
# MCP Client Integration Tests
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.nightly
class TestMCPClient:
    """N10: MCP Client integration tests."""

    @pytest_asyncio.fixture(autouse=True)
    async def mcp_server(self):
        """Start a static-mode MCP server for ssb_sqlite datasource."""
        port = find_free_port()
        server = DatusMCPServer(datasource="ssb_sqlite", config_path=CONFIG_PATH, stateless_http=True)
        app = server.get_streamable_http_app()
        uvi_server, task = await start_uvicorn(app, port)
        self.url = f"http://127.0.0.1:{port}/mcp"
        yield
        await stop_uvicorn(uvi_server, task)
        server.close()

    async def test_error_handling_invalid_sql(self):
        """N10-07a: execute_sql with invalid SQL returns proper error via MCP."""
        async with mcp_http_session(self.url) as session:
            result = await session.call_tool("execute_sql", {"sql": "SELECT * FROM nonexistent_xyz_table"})
            data = parse_tool_result(result)

            assert data["success"] == 0, "execute_sql with invalid table should return success=0"
            assert "nonexistent_xyz_table" in data["error"]

    async def test_error_handling_nonexistent_table_describe(self):
        """N10-07b: describe_table for nonexistent table returns a clear failure."""
        async with mcp_http_session(self.url) as session:
            result = await session.call_tool("describe_table", {"table_name": "nonexistent_xyz_table"})
            data = parse_tool_result(result)

            assert data["success"] == 0, "describe_table with nonexistent table should return success=0"
            assert "does not exist or has no columns" in data.get("error", "")

    async def test_large_result_set(self):
        """N10-08: Large query result is properly handled (compressed/truncated)."""
        async with mcp_http_session(self.url) as session:
            result = await session.call_tool("execute_sql", {"sql": "SELECT * FROM lineorder LIMIT 500"})
            data = parse_tool_result(result)

            assert data["success"] == 1, f"execute_sql should succeed, got error: {data.get('error')}"
            # Result should contain data in some form
            result_str = str(data["result"])
            assert len(result_str) > 100, f"Large result should have substantial content, got len={len(result_str)}"

    async def test_concurrent_tool_calls(self):
        """N10-09: Multiple concurrent tool calls all succeed."""
        async with mcp_http_session(self.url) as session:
            # Run 3 different tool calls concurrently
            results = await asyncio.gather(
                session.call_tool("list_tables", {}),
                session.call_tool("describe_table", {"table_name": "customer"}),
                session.call_tool("execute_sql", {"sql": "SELECT COUNT(*) as cnt FROM supplier"}),
            )

            assert len(results) == 3, f"Should have 3 results, got {len(results)}"

            # Verify all succeeded
            for i, result in enumerate(results):
                data = parse_tool_result(result)
                assert data["success"] == 1, f"Concurrent call {i} should succeed, got error: {data.get('error')}"
                if i == 0:
                    assert "lineorder" in str(data["result"]).lower()
                elif i == 1:
                    assert "c_custkey" in {col["name"] for col in data["result"]["columns"]}
                else:
                    assert data["result"]["original_columns"] == ["cnt"]


# =============================================================================
# Static Mode: Tool Registration & Execution (needs real DB/KB)
# =============================================================================


@pytest.mark.nightly
class TestMCPToolRegistration:
    """Test MCP tool registration with real server."""

    @pytest.fixture
    def server(self):
        """Create a test server instance."""
        server = create_server(datasource="ssb_sqlite", config_path=CONFIG_PATH)
        yield server
        server.close()

    @pytest.mark.asyncio
    async def test_list_tools(self, server):
        """Test that tools are registered with FastMCP."""
        tools = await server.mcp.list_tools()
        assert STATIC_EXPECTED_TOOLS <= {tool.name for tool in tools}


@pytest.mark.nightly
class TestMCPToolExecution:
    """Test MCP tool execution with real server."""

    @pytest.fixture
    def server(self):
        """Create a test server instance."""
        server = create_server(datasource="ssb_sqlite", config_path=CONFIG_PATH)
        yield server
        server.close()

    @pytest.mark.asyncio
    async def test_call_list_tables(self, server):
        """Test calling list_tables tool."""
        result = await server.mcp.call_tool("list_tables", {})
        assert result[0][0].type == "text"

    @pytest.mark.asyncio
    async def test_call_list_subject_tree(self, server):
        """Test calling list_subject_tree tool."""
        result = await server.mcp.call_tool("list_subject_tree", {})
        assert result[0][0].type == "text"


@pytest.mark.nightly
class TestMCPServerHonorsSqlReadOnly:
    """``agent.sql_read_only`` over the MCP tool surface.

    This is the path the switch exists for: the MCP server builds its tools with
    ``create_static``/``create_dynamic``, which pass an ``AgentConfig`` but never
    a ``read_only`` flag, and its tool instances never see ``PermissionHooks`` at
    all. Any client holding an API key reaches ``execute_sql`` directly, so the
    deployment posture has to be enforced by the tool itself.
    """

    @pytest.fixture
    def server(self):
        server = create_server(datasource="ssb_sqlite", config_path=CONFIG_PATH)
        yield server
        server.close()

    @staticmethod
    async def _call_execute_sql(server, sql):
        """In-process FastMCP dispatch returns ``(content_blocks, structured)``;
        take the structured payload. ``parse_tool_result`` above is for
        ``ClientSession`` results and does not apply here."""
        _, structured = await server.mcp.call_tool("execute_sql", {"sql": sql})
        return structured

    @pytest.mark.asyncio
    async def test_static_tools_report_read_only_when_the_config_is_hardened(self, server):
        """The factories pass no ``read_only``, so the tool has to take it from
        the config — otherwise anything asking whether this MCP tool is
        read-only would be told it is writable."""
        assert server.db_tool.read_only is False

        server.agent_config.harden_sql_read_only()

        assert server.db_tool.read_only is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "sql",
        [
            "INSERT INTO customer (c_custkey) VALUES (999999)",
            "UPDATE customer SET c_name = 'x'",
            "DELETE FROM customer",
            "DROP TABLE customer",
            "CREATE TABLE mcp_readonly_probe (id INT)",
        ],
    )
    async def test_execute_sql_over_mcp_refuses_writes(self, server, sql):
        server.agent_config.harden_sql_read_only()

        payload = await self._call_execute_sql(server, sql)

        assert payload["success"] == 0
        assert "read-only" in str(payload.get("error", "")).lower()

    @pytest.mark.asyncio
    async def test_execute_sql_over_mcp_refuses_a_write_smuggled_behind_a_read(self, server):
        """``parse_sql_type`` classifies only the FIRST statement, so this
        routes to the read path — where the shared statement-shape check
        refuses it for being multi-statement rather than for being a write.
        Different message, same outcome: the DROP never runs."""
        server.agent_config.harden_sql_read_only()

        payload = await self._call_execute_sql(server, "SELECT 1; DROP TABLE customer")

        assert payload["success"] == 0
        assert "multi-statement" in str(payload.get("error", "")).lower()

        survived = await self._call_execute_sql(server, "SELECT COUNT(*) AS cnt FROM customer")
        assert survived["success"] == 1

    @pytest.mark.asyncio
    async def test_execute_sql_over_mcp_still_reads(self, server):
        """The gate must not cost the server its actual job."""
        server.agent_config.harden_sql_read_only()

        payload = await self._call_execute_sql(server, "SELECT COUNT(*) AS cnt FROM customer")

        assert payload["success"] == 1

    @pytest.mark.asyncio
    async def test_writes_are_not_blocked_by_default(self, server):
        """The switch is opt-in; an unhardened server keeps its behaviour."""
        assert server.db_tool.read_only is False
