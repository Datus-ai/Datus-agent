import json
import sqlite3
from pathlib import Path

import pytest

from datus.configuration.agent_config import AgentConfig
from datus.tools.db_tools.db_manager import db_manager_instance
from datus.tools.func_tool.base import trans_to_function_tool
from datus.tools.func_tool.database import DBFuncTool
from datus.utils.constants import DBType


@pytest.mark.acceptance
class TestDBFuncToolIntegrationReal:
    """Real integration tests for DBFuncTool with actual databases.

    These tests use real database files from tests/data directory.
    """

    @pytest.mark.asyncio
    async def test_duplicate_sql_arguments_do_not_modify_database(self, tmp_path):
        from datus.tools.db_tools.config import SQLiteConfig
        from datus.tools.db_tools.sqlite_connector import SQLiteConnector

        db_path = tmp_path / "duplicate-args.db"
        with sqlite3.connect(db_path) as db:
            db.execute("CREATE TABLE events (id INTEGER)")
        connector = SQLiteConnector(SQLiteConfig(db_path=str(db_path)))
        try:
            tool = trans_to_function_tool(DBFuncTool(connector).execute_sql)
            result = await tool.on_invoke_tool(
                None, '{"sql":"INSERT INTO events VALUES (1)","sql":"INSERT INTO events VALUES (2)"}'
            )
            assert result["success"] == 0
            assert "Duplicate JSON key 'sql'" in result["error"]
            with sqlite3.connect(db_path) as db:
                assert db.execute("SELECT id FROM events").fetchall() == []

            retry = await tool.on_invoke_tool(None, json.dumps({"sql": "INSERT INTO events VALUES (3)"}))
            assert retry["success"] == 1, retry
            with sqlite3.connect(db_path) as db:
                assert db.execute("SELECT id FROM events").fetchall() == [(3,)]
        finally:
            connector.close()

    @pytest.mark.asyncio
    async def test_large_catalog_pages_survive_connector_and_tool_recreation(self, tmp_path):
        from types import SimpleNamespace

        from datus.tools.db_tools.config import SQLiteConfig
        from datus.tools.db_tools.sqlite_connector import SQLiteConnector
        from datus.utils.tool_result_store import ACTIVE_RESULT_STORE, ToolResultStore

        path = tmp_path / "catalog.db"
        with sqlite3.connect(path) as db:
            db.executescript(";".join(f"CREATE TABLE table_{i:05d} (id INTEGER)" for i in range(2200)))
        connector = SQLiteConnector(SQLiteConfig(db_path=str(path)))
        store = ToolResultStore(SimpleNamespace(dir=tmp_path / "session"))
        token = ACTIVE_RESULT_STORE.set(store)
        try:
            tool = DBFuncTool(connector)
            first = await trans_to_function_tool(tool.list_tables).on_invoke_tool(None, "{}")
            assert first["success"] == 1, first
            page = first["result"]
            assert page["total"] == 2200 and len(page["items"]) == 200
            rid = page["extra"]["snapshot_id"]
            # A newly constructed tool reads the same session's snapshot even
            # after the source database has changed and its connector is closed.
            with sqlite3.connect(path) as db:
                db.execute("DROP TABLE table_02199")
            restored_tool = DBFuncTool(connector)
            connector.close()
            tail = restored_tool.list_tables(snapshot_id=rid, offset=200, page_size=3000)
            assert tail.success == 1, tail.error
            assert tail.result["total"] == 2200 and not tail.result["has_more"]
            names = [row["qualified_name"].split(".")[-1] for row in page["items"] + tail.result["items"]]
            assert names == [f"table_{i:05d}" for i in range(2200)]
        finally:
            ACTIVE_RESULT_STORE.reset(token)
            connector.close()

    @pytest.fixture
    def ssb_sqlite_config(self):
        """Load SSB SQLite datasource configuration."""
        from tests.conftest import load_acceptance_config

        return load_acceptance_config(datasource="ssb_sqlite", home="tests")

    @pytest.fixture
    def ssb_db_tool(self, ssb_sqlite_config):
        """Create DBFuncTool for SSB SQLite database."""
        from datus.tools.func_tool.database import db_function_tool_instance_multi

        return db_function_tool_instance_multi(ssb_sqlite_config)

    # ==================== SQLite Tests ====================

    @pytest.mark.asyncio
    async def test_datasource_identity_is_invocable_without_private_connection_fields(self, ssb_db_tool):
        """The real function-tool adapter exposes only configured public coordinates."""
        tool = next(tool for tool in ssb_db_tool.available_tools() if tool.name == "get_datasource_identity")
        result = await tool.on_invoke_tool(None, "{}")
        assert result["success"] == 1, result
        assert result["result"]["datasource"] == ssb_db_tool._default_datasource
        assert result["result"]["identity"]["type"] == DBType.SQLITE
        assert set(result["result"]["identity"]) <= {
            "type",
            "host",
            "port",
            "database",
            "catalog",
            "schema",
            "account",
            "path",
        }
        assert result["result"]["identity_status"] == "resolved"
        assert Path(result["result"]["identity"]["path"]).is_absolute()

    def test_sqlite_list_tables_returns_actual_tables(self, ssb_db_tool):
        """Test that list_tables returns actual tables from SSB.db."""
        result = ssb_db_tool.list_tables()

        assert result.success == 1
        table_names = [t["qualified_name"].split(".")[-1] for t in result.result]
        # SSB database has: date, supplier, customer, part, lineorder
        expected_tables = {"date", "supplier", "customer", "part", "lineorder"}
        assert expected_tables.issubset(set(table_names))

    def test_sqlite_describe_table_returns_columns(self, ssb_db_tool):
        """Test that describe_table returns actual column info."""
        result = ssb_db_tool.describe_table("customer")

        assert result.success == 1
        assert "columns" in result.result
        columns = result.result["columns"]
        assert {"c_custkey", "c_name"}.issubset({col["name"] for col in columns})

        # Check column structure
        for col in columns:
            assert "name" in col
            assert "type" in col

    def test_sqlite_describe_table_surfaces_constraints(self, tmp_path):
        """Constraint facts (composite pk, NOT NULL, default) survive the real connector round-trip."""
        import sqlite3

        from datus.tools.db_tools.config import SQLiteConfig
        from datus.tools.db_tools.sqlite_connector import SQLiteConnector

        db_path = tmp_path / "constraints.db"
        conn = sqlite3.connect(db_path)
        conn.execute(
            """
            CREATE TABLE snapshot (
                etl_dt TEXT NOT NULL,
                org_no TEXT NOT NULL,
                amount REAL,
                status TEXT DEFAULT 'new',
                PRIMARY KEY (etl_dt, org_no)
            )
            """
        )
        conn.commit()
        conn.close()

        connector = SQLiteConnector(SQLiteConfig(db_path=str(db_path)))
        tool = DBFuncTool(connector)
        result = tool.describe_table("snapshot")

        assert result.success == 1, f"Expected success but got error: {result.error}"
        cols = {c["name"]: c for c in result.result["columns"]}
        assert cols["etl_dt"]["pk"] is True
        assert cols["org_no"]["pk"] is True
        assert cols["etl_dt"]["nullable"] is False
        assert "pk" not in cols["amount"]
        assert "nullable" not in cols["amount"]
        assert cols["status"]["default_value"] == "'new'"

    def test_sqlite_read_query_executes_sql(self, ssb_db_tool):
        """Test that read_query executes actual SQL."""
        result = ssb_db_tool.read_query("SELECT COUNT(*) as cnt FROM customer")

        assert result.success == 1
        assert result.result["original_rows"] == 1
        assert result.result["original_columns"] == ["cnt"]

    def test_sqlite_read_query_with_limit(self, ssb_db_tool):
        """Test read_query with LIMIT clause."""
        result = ssb_db_tool.read_query("SELECT * FROM customer LIMIT 5")

        assert result.success == 1
        assert result.result["original_rows"] == 5

    def test_sqlite_read_query_invalid_sql_returns_error(self, ssb_db_tool):
        """Test that invalid SQL returns an error."""
        result = ssb_db_tool.read_query("SELECT * FROM nonexistent_table_xyz")

        assert result.success == 0
        assert "nonexistent_table_xyz" in result.error

    def test_sqlite_available_tools_correct_count(self, ssb_db_tool):
        """Test that SQLite returns correct number of tools."""
        tools = ssb_db_tool.available_tools()

        # SQLite should have: list_tables, describe_table, execute_sql
        # No list_databases (single file), no list_schemas (SQLite doesn't have schemas)
        tool_names = {t.name for t in tools}
        assert "list_tables" in tool_names
        assert "describe_table" in tool_names
        assert "execute_sql" in tool_names

    def test_sqlite_connector_dialect(self, ssb_db_tool):
        """Test that SQLite connector has correct dialect."""
        assert ssb_db_tool.connector.dialect == DBType.SQLITE

    def test_single_connector_mode_backward_compatibility(self, ssb_sqlite_config):
        """Test that db_function_tool_instance still works (auto-creates DBManager)."""
        from datus.tools.func_tool.database import db_function_tool_instance

        tool = db_function_tool_instance(ssb_sqlite_config)

        assert tool.connector.dialect == DBType.SQLITE


@pytest.mark.acceptance
class TestSqliteMultiConnector:
    @pytest.fixture
    def agent_config(self):
        """Load acceptance config for the multi-database ``bird_sqlite`` datasource.

        ``bird_sqlite`` is a single datasource backed by a glob ``path_pattern``;
        its matched files (``california_schools``, ``card_games``, ...) are its
        databases, routed by ``(datasource, database)``.
        """
        from tests.conftest import load_acceptance_config

        return load_acceptance_config(datasource="bird_sqlite", home="tests")

    @pytest.fixture
    def db_tool(self, agent_config):
        """Create DBFuncTool for the bird_sqlite multi-database datasource."""
        from datus.tools.func_tool.database import db_function_tool_instance_multi

        return db_function_tool_instance_multi(agent_config)

    # ==================== Multi-Connector Mode Tests ====================

    def test_connector_mode_initialization(self, db_tool):
        """Test that multi-connector mode initializes correctly."""

        assert db_tool._default_datasource == "bird_sqlite"
        assert db_tool._connector_cache_size > 1

    def test_database(self, db_tool):
        # A glob datasource enumerates its matched files as databases.
        result = db_tool.list_databases()
        assert result.success == 1
        available_names = set(result.result)
        assert {"california_schools", "card_games"}.issubset(available_names)

    def test_tables(self, db_tool):
        # Route within the single datasource by database (the glob-matched file).
        result = db_tool.list_tables(database="california_schools")
        assert result.success == 1
        assert len(result.result) > 1
        table_names = set([item["qualified_name"].split(".")[-1] for item in result.result])
        assert {"frpm", "satscores", "schools"}.issubset(table_names)

        result = db_tool.list_tables(database="card_games")
        assert result.success == 1
        assert len(result.result) > 1
        table_names = set([item["qualified_name"].split(".")[-1] for item in result.result])
        assert {"cards", "legalities", "set_translations", "foreign_data", "rulings", "sets"}.issubset(table_names)


@pytest.mark.acceptance
class TestDuckDBTool:
    """Test the DuckDBTool class."""

    @pytest.fixture
    def duckdb_arrow_policy(self, monkeypatch):
        from types import SimpleNamespace

        from datus.tools.policy_runtime import PolicyRuntime

        runtime = PolicyRuntime(None)
        runtime._runtimes = [
            (
                "result",
                SimpleNamespace(
                    after_read_result=lambda table, **_: SimpleNamespace(allowed=True, result=table.slice(0, 1))
                ),
            )
        ]
        monkeypatch.setattr("datus.tools.func_tool.bulk_query_tools.PolicyRuntime", lambda config: runtime)

    @pytest.fixture
    def duckdb_transfer(self, tmp_path, request):
        from datus.tools.db_tools.config import DuckDBConfig
        from datus.tools.db_tools.duckdb_connector import DuckdbConnector

        connector = DuckdbConnector(
            DuckDBConfig(db_path=str(tmp_path / "transfer.duckdb"), **getattr(request, "param", {}))
        )
        with connector.exclusive_connection() as connection:
            connection.execute("CREATE SCHEMA staging; SET schema='staging'")
            try:
                yield DBFuncTool(connector, filesystem_root=str(tmp_path)), connection
            finally:
                connector.close()

    @pytest.mark.parametrize("active_parent", [False, True], ids=["autocommit", "parent_transaction"])
    def test_duckdb_transfer_rolls_back_truncate(self, duckdb_transfer, active_parent):
        tool, connection = duckdb_transfer
        connection.execute(
            "CREATE TABLE parent_work (id INT); CREATE TABLE orders (id INT PRIMARY KEY); INSERT INTO orders VALUES (7)"
        )
        if active_parent:
            connection.execute("BEGIN; INSERT INTO parent_work VALUES (42)")

        result = tool.transfer_query_result("SELECT 1 AS id FROM range(2)", target_table="orders")

        assert result.success == 0, result.result
        assert result.result["stage"] == "target_write", result.error
        assert result.result["error_code"] == "500011"
        assert connection.execute("SELECT * FROM parent_work").fetchall() == ([(42,)] if active_parent else [])
        if active_parent:
            connection.execute("ROLLBACK")
        assert connection.execute("SELECT * FROM parent_work").fetchall() == []
        assert connection.execute("SELECT * FROM orders").fetchall() == [(7,)]
        assert connection.execute(
            "SELECT constraint_type FROM duckdb_constraints() WHERE table_name='orders' ORDER BY constraint_type"
        ).fetchall() == [("NOT NULL",), ("PRIMARY KEY",)]

    def test_duckdb_transfer_rejects_parent_temp_table_without_committing(self, duckdb_transfer):
        tool, connection = duckdb_transfer
        connection.execute(
            "CREATE TABLE parent_work (id INT); CREATE TEMP TABLE orders (id INT); INSERT INTO orders VALUES (7)"
        )
        connection.execute("BEGIN; INSERT INTO parent_work VALUES (42)")

        result = tool.transfer_query_result("SELECT 1 AS id", target_table="orders")

        assert connection.execute("SELECT * FROM parent_work").fetchall() == [(42,)]
        connection.execute("ROLLBACK")
        assert connection.execute("SELECT * FROM parent_work").fetchall() == []
        assert connection.execute("SELECT * FROM orders").fetchall() == [(7,)]
        assert result.success == 0, result.result
        assert result.result["stage"] == "target_prepare"
        assert "session-local temporary table" in result.error

    def test_duckdb_transfer_rolls_back_create(self, duckdb_transfer, duckdb_arrow_policy):
        tool, connection = duckdb_transfer

        result = tool.transfer_query_result(
            "SELECT 1234567890123456789::DECIMAL(19, 0) AS amount", target_table="orders"
        )

        assert result.success == 0, result.result
        assert result.result["stage"] == "target_write", result.error
        assert result.result["error_code"] == "500006"
        assert connection.execute("SELECT table_name FROM duckdb_tables() WHERE table_name='orders'").fetchall() == []

    def test_duckdb_transfer_large_value_maps_columns_by_name(self, duckdb_transfer):
        tool, connection = duckdb_transfer
        connection.execute('CREATE TABLE orders (id INT, "order" VARCHAR); CREATE TABLE parent_work (id INT)')
        connection.execute("BEGIN; INSERT INTO parent_work VALUES (42)")

        result = tool.transfer_query_result("SELECT repeat('x', 1048577) AS \"order\", 9 AS id", target_table="orders")

        assert result.success == 1, result.error
        assert result.result["rows_transferred"] == result.result["transferred_row_count"] == 1
        assert connection.execute("SELECT * FROM parent_work").fetchall() == [(42,)]
        connection.execute("ROLLBACK")
        assert connection.execute("SELECT * FROM parent_work").fetchall() == []
        assert connection.execute("SELECT * FROM orders").fetchall() == [(9, "x" * 1048577)]

    @pytest.mark.parametrize("mode, expected_rows", [("replace", []), ("append", [(7,)])])
    def test_duckdb_transfer_empty_result_existing_table(self, duckdb_transfer, mode, expected_rows):
        tool, connection = duckdb_transfer
        connection.execute("CREATE TABLE orders (id BIGINT); INSERT INTO orders VALUES (7)")

        result = tool.transfer_query_result("SELECT 1::BIGINT AS id WHERE false", target_table="orders", mode=mode)

        assert result.success == 1, result.error
        assert result.result["rows_transferred"] == result.result["transferred_row_count"] == 0
        assert result.result["target_table_created"] is False
        assert connection.execute("SELECT * FROM orders").fetchall() == expected_rows

    def test_duckdb_transfer_empty_replace_creates_table(self, duckdb_transfer):
        tool, connection = duckdb_transfer

        result = tool.transfer_query_result("SELECT 1::BIGINT AS id WHERE false", target_table="orders")

        assert result.success == 1, result.error
        assert result.result["rows_transferred"] == result.result["transferred_row_count"] == 0
        assert result.result["target_table_created"] is True
        assert '"id" BIGINT' in result.result["target_table_create_sql"]
        assert connection.execute("SELECT * FROM orders").fetchall() == []

    def test_duckdb_transfer_empty_append_requires_table(self, duckdb_transfer):
        tool, connection = duckdb_transfer

        result = tool.transfer_query_result("SELECT 1 AS id WHERE false", target_table="orders", mode="append")

        assert result.success == 0
        assert result.result["stage"] == "target_prepare"
        assert result.result["error_code"] == "500010"
        assert connection.execute("SELECT table_name FROM duckdb_tables() WHERE table_name='orders'").fetchall() == []

    @pytest.mark.parametrize("duckdb_transfer", [{"enable_external_access": True}], indirect=True)
    def test_duckdb_transfer_rejects_read_only_attachment_even_for_empty_append(self, duckdb_transfer, tmp_path):
        import duckdb

        tool, connection = duckdb_transfer
        path = tmp_path / "readonly.duckdb"
        with duckdb.connect(str(path)) as attached:
            attached.execute("CREATE TABLE orders (id INT); INSERT INTO orders VALUES (7)")
        connection.execute(f"ATTACH '{path}' AS archive (READ_ONLY); SET search_path='staging,archive.main'")

        result = tool.transfer_query_result("SELECT 1 AS id WHERE false", target_table="orders", mode="append")

        assert result.success == 0, result.result
        assert result.result["stage"] == "target_prepare"
        assert result.result["error_code"] == "500004"
        assert "read-only" in result.error.lower()
        assert connection.execute("SELECT * FROM archive.main.orders").fetchall() == [(7,)]

    def test_duckdb_transfer_does_not_truncate_table_outside_qualified_lookup(self, duckdb_transfer):
        import duckdb

        tool, connection = duckdb_transfer
        connection.execute(
            "ATTACH ':memory:' AS archive; CREATE SCHEMA archive.staging; "
            "CREATE TABLE archive.main.orders (id INT); INSERT INTO archive.main.orders VALUES (7); "
            "SET search_path='archive.staging,main'"
        )
        with pytest.raises(duckdb.CatalogException, match="does not exist"):
            connection.execute("EXPLAIN TRUNCATE TABLE archive.orders")

        result = tool.transfer_query_result("SELECT 1 AS id", target_table="archive.orders")

        assert connection.execute("SELECT * FROM archive.main.orders").fetchall() == [(7,)]
        assert result.success == 1, result.error
        assert result.result["target_table_created"] is True
        assert connection.execute("SELECT * FROM archive.staging.orders").fetchall() == [(1,)]

    @pytest.mark.parametrize("duckdb_transfer", [{"enable_external_access": True}], indirect=True)
    def test_duckdb_transfer_reports_physical_target_from_search_path(self, duckdb_transfer, tmp_path):
        tool, connection = duckdb_transfer
        connection.execute(
            f"ATTACH '{tmp_path / 'archive.duckdb'}' AS archive; CREATE SCHEMA archive.reporting; "
            "CREATE TABLE archive.reporting.orders (id INT); INSERT INTO archive.reporting.orders VALUES (7); "
            "SET search_path='staging,archive.reporting'"
        )

        result = tool.transfer_query_result("SELECT 1 AS id", target_table="orders")

        assert result.success == 1, result.error
        assert connection.execute("SELECT * FROM archive.reporting.orders").fetchall() == [(1,)]
        target = result.result["deliverable_target"]["target"]
        assert (target["database"], target["schema"], target["table"]) == ("archive", "reporting", "orders")

    def test_duckdb_transfer_preserves_authorized_arrow_types(self, duckdb_transfer, duckdb_arrow_policy):
        from datetime import date, datetime, time
        from decimal import Decimal

        tool, connection = duckdb_transfer
        result = tool.transfer_query_result(
            """
            SELECT 1.125::DECIMAL(7, 3) AS amount, DATE '2026-01-02' AS day,
                   TIMESTAMP '2026-01-02 03:04:05.006' AS ts, TIME '03:04:05.006' AS clock,
                   blob 'abc' AS raw, {'key': 7} AS payload, [1, 2] AS items,
                   NULL AS "all null"
            FROM range(2)
            """,
            target_table="orders",
        )

        assert result.success == 1, result.error
        assert result.result["source_row_count"] == result.result["transferred_row_count"] == 1
        assert result.result["target_table_created"] is True
        assert '"all null" VARCHAR' in result.result["target_table_create_sql"]
        assert [column[1] for column in connection.execute("DESCRIBE orders").fetchall()] == [
            "DECIMAL(18,3)",
            "DATE",
            "TIMESTAMP",
            "TIME",
            "VARCHAR",
            "VARCHAR",
            "VARCHAR",
            "VARCHAR",
        ]
        assert connection.execute("SELECT * FROM orders").fetchall() == [
            (
                Decimal("1.125"),
                date(2026, 1, 2),
                datetime(2026, 1, 2, 3, 4, 5, 6000),
                time(3, 4, 5, 6000),
                "b'abc'",
                "{'key': 7}",
                "[1 2]",
                None,
            )
        ]

    def test_duckdb_transfer_refuses_to_replace_view(self, duckdb_transfer):
        tool, connection = duckdb_transfer
        connection.execute("CREATE VIEW orders AS SELECT 7 AS id")

        result = tool.transfer_query_result("SELECT 1 AS id", target_table="orders")

        assert result.success == 0
        assert result.result["stage"] == "target_prepare"
        assert "base table" in result.error
        assert connection.execute("SELECT * FROM orders").fetchall() == [(7,)]

    @pytest.fixture
    def duckdb_config(self):
        """Load DuckDB datasource configuration."""
        from tests.conftest import load_acceptance_config

        return load_acceptance_config(datasource="duckdb", home="tests")

    @pytest.fixture
    def duckdb_tool(self, duckdb_config):
        """Create DBFuncTool for DuckDB database."""
        from datus.tools.func_tool.database import db_function_tool_instance_multi

        return db_function_tool_instance_multi(duckdb_config)

    # ==================== DuckDB Tests ====================

    def test_duckdb_list_tables_in_schema(self, duckdb_tool):
        """Test that list_tables returns tables from mf_demo schema."""
        result = duckdb_tool.list_tables(schema_name="mf_demo")

        assert result.success == 1
        table_names = [t["qualified_name"].split(".")[-1] for t in result.result]
        # DuckDB has: mf_demo_countries, mf_demo_customers, mf_demo_transactions, mf_time_spine
        expected_tables = {"mf_demo_countries", "mf_demo_customers", "mf_demo_transactions", "mf_time_spine"}
        assert expected_tables.issubset(set(table_names))

    def test_duckdb_list_schemas_returns_schemas(self, duckdb_tool):
        """Test that list_schemas returns available schemas."""
        result = duckdb_tool.list_schemas()

        assert result.success == 1
        schemas = result.result
        # Should include mf_demo schema
        assert "mf_demo" in schemas

    def test_duckdb_describe_table_returns_columns(self, duckdb_tool):
        """Test that describe_table returns column info for DuckDB table."""
        result = duckdb_tool.describe_table("mf_demo_customers", schema_name="mf_demo")

        assert result.success == 1
        assert "columns" in result.result
        columns = result.result["columns"]
        assert {col["name"] for col in columns} == {"country", "ds", "id_customer"}

    def test_duckdb_read_query_executes_sql(self, duckdb_tool):
        """Test that read_query executes SQL on DuckDB."""
        result = duckdb_tool.read_query("SELECT COUNT(*) as cnt FROM mf_demo.mf_demo_customers")

        assert result.success == 1
        assert result.result["original_rows"] == 1
        assert result.result["original_columns"] == ["cnt"]

    def test_duckdb_read_query_with_schema_qualified_table(self, duckdb_tool):
        """Test read_query with schema-qualified table name."""
        result = duckdb_tool.read_query("SELECT * FROM mf_demo.mf_demo_countries LIMIT 3")

        assert result.success == 1
        assert result.result["original_rows"] == 3

    def test_duckdb_connector_dialect(self, duckdb_tool):
        """Test that DuckDB connector has correct dialect."""
        assert duckdb_tool.connector.dialect == DBType.DUCKDB

    def test_duckdb_available_tools_includes_list_schemas(self, duckdb_tool):
        """Test that DuckDB tools include list_schemas."""
        tools = duckdb_tool.available_tools()
        tool_names = {t.name for t in tools}

        # DuckDB supports schemas
        assert "list_schemas" in tool_names
        assert "list_tables" in tool_names
        assert "describe_table" in tool_names
        assert "execute_sql" in tool_names


# =============================================================================
# Connector interface tests (merged from test_regression_db.py)
# =============================================================================


@pytest.mark.acceptance
class TestConnectorInterface:
    """Test BaseSqlConnector.test_connection() directly."""

    def test_sqlite_test_connection(self):
        """Test SQLite connector test_connection() health check."""
        from datus_db_core import connector_registry

        from datus.tools.db_tools.config import SQLiteConfig

        config = SQLiteConfig(db_path="tests/data/SSB.db")
        connector = connector_registry.create_connector("sqlite", config)
        try:
            result = connector.test_connection()
            assert result is True
        finally:
            connector.close()

    def test_duckdb_test_connection(self):
        """Test DuckDB connector test_connection() health check."""
        from datus_db_core import connector_registry

        from datus.tools.db_tools.config import DuckDBConfig

        config = DuckDBConfig(db_path="tests/data/demo_duckdb/duck.db")
        connector = connector_registry.create_connector("duckdb", config)
        try:
            result = connector.test_connection()
            assert result is True
        finally:
            connector.close()


# =============================================================================
# Acceptance: DB error scenarios, scoped tables, search table
# =============================================================================


@pytest.mark.acceptance
class TestDBFuncToolErrors:
    """N11-07: read_query failure scenarios with real SSB SQLite database."""

    @pytest.fixture
    def ssb_config(self):
        from tests.conftest import load_acceptance_config

        return load_acceptance_config(datasource="ssb_sqlite", home="tests")

    @pytest.fixture
    def ssb_db_tool(self, ssb_config):
        from datus.tools.func_tool.database import db_function_tool_instance_multi

        return db_function_tool_instance_multi(ssb_config)

    def test_read_query_nonexistent_table(self, ssb_db_tool):
        """N11-07a: read_query with nonexistent table returns meaningful error."""
        result = ssb_db_tool.read_query("SELECT * FROM nonexistent_xyz_table")

        assert result.success == 0, "Should fail for nonexistent table"
        assert len(result.error) > 10, f"Error message should be descriptive, got: {result.error}"

    def test_read_query_invalid_sql_syntax(self, ssb_db_tool):
        """N11-07b: read_query with completely invalid SQL returns error."""
        result = ssb_db_tool.read_query("COMPLETELY INVALID SQL STATEMENT")

        assert result.success == 0, "Should fail for invalid SQL"
        assert "Only read-only queries" in result.error


@pytest.mark.acceptance
class TestScopedTables:
    """N11-09: Scoped tables filtering with real SSB SQLite database."""

    @pytest.fixture
    def ssb_config(self):
        from tests.conftest import load_acceptance_config

        return load_acceptance_config(datasource="ssb_sqlite", home="tests")

    @pytest.fixture
    def scoped_db_tool(self, ssb_config):
        """Create DBFuncTool with scoped_tables limited to customer and lineorder."""
        db_manager = db_manager_instance(ssb_config.datasource_configs)
        return DBFuncTool(
            db_manager,
            agent_config=ssb_config,
            default_datasource=ssb_config.current_datasource,
            scoped_tables=["customer", "lineorder"],
        )

    def test_list_tables_respects_scope(self, scoped_db_tool):
        """N11-09a: list_tables only returns tables within scoped_tables."""
        result = scoped_db_tool.list_tables()

        assert result.success == 1, f"list_tables should succeed, got error: {result.error}"
        table_names = [t["qualified_name"].split(".")[-1] for t in result.result]

        assert "customer" in table_names, "customer should be in scoped results"
        assert "lineorder" in table_names, "lineorder should be in scoped results"
        assert "supplier" not in table_names, "supplier should be filtered out by scope"
        assert "part" not in table_names, "part should be filtered out by scope"
        assert "date" not in table_names, "date should be filtered out by scope"

    def test_describe_table_blocked_by_scope(self, ssb_config):
        """N11-09b: describe_table rejects tables outside scoped_tables."""
        db_manager = db_manager_instance(ssb_config.datasource_configs)
        scoped_tool = DBFuncTool(
            db_manager,
            agent_config=ssb_config,
            default_datasource=ssb_config.current_datasource,
            scoped_tables=["customer"],
        )

        # Allowed table should work
        allowed_result = scoped_tool.describe_table("customer")
        assert allowed_result.success == 1, (
            f"describe_table for scoped table should succeed, got: {allowed_result.error}"
        )
        assert "columns" in allowed_result.result, "Should have columns in result"

        # Blocked table should fail
        blocked_result = scoped_tool.describe_table("supplier")
        assert blocked_result.success == 0, "describe_table for out-of-scope table should fail"
        assert "scope" in blocked_result.error.lower()


@pytest.mark.acceptance
class TestSearchTable:
    """N11-08: search_table RAG functionality."""

    def test_search_table_available_tools(self, agent_config: AgentConfig):
        """N11-08: Verify search_table presence in available_tools depends on has_schema."""
        from datus.tools.func_tool.database import db_function_tool_instance_multi

        db_tool = db_function_tool_instance_multi(agent_config)

        tools = db_tool.available_tools()
        tool_names = {tool.name for tool in tools}

        # search_table should be in available_tools only if schema RAG exists
        if hasattr(db_tool, "has_schema") and db_tool.has_schema:
            assert "search_table" in tool_names, "search_table should be available when schema RAG exists"
        else:
            assert "search_table" not in tool_names, "search_table should not be available without schema RAG"


@pytest.mark.acceptance
class TestAllToolsNameContract:
    """all_tools_name() is the agent-facing tool surface, minus non-tool methods.

    It feeds two consumers: VALID_TOOL_METHODS (datus/api/services/agent_service.py,
    the saas editor catalog returned by GET /agent/use_tools) and the permission
    registry (AgenticNode._populate_tool_registry). Two kinds of public methods
    must never leak into it: framework plumbing (``to_function_tool``) and the
    internal statement-dispatch helpers of the unified ``execute_sql`` entry point
    (``read_query`` / ``execute_write`` / ``execute_ddl`` / ``get_table_ddl``),
    which are never decorated and never mounted as tools.
    """

    def test_all_tools_name_includes_decorated_tools(self):
        """Every @mcp_tool()-decorated method is part of the surface."""
        from datus.utils.mcp_decorators import get_mcp_tools

        names = DBFuncTool.all_tools_name()

        assert len(names) == len(set(names)), "no duplicate tool names"
        decorated = {name for name, _, _ in get_mcp_tools(DBFuncTool)}
        assert decorated == {
            "search_table",
            "list_databases",
            "list_schemas",
            "list_tables",
            "describe_table",
            "execute_sql",
            "load_file_as_table",
            "plan_datasource",
            "import_database_file",
            "check_datasource_quality",
            "get_migration_capabilities",
            "suggest_table_layout",
            "validate_ddl",
        }
        assert decorated.issubset(set(names))

    def test_all_tools_name_includes_directly_mounted_tools(self):
        """Tools gen_job mounts directly stay in the surface so the permission
        registry can classify them under db_tools — dropping them would silently
        disable the ASK gate on ``transfer_query_result``. The other three also
        carry @mcp_tool now; ``transfer_query_result`` does not."""
        names = set(DBFuncTool.all_tools_name())

        for tool in ("transfer_query_result", "get_migration_capabilities", "suggest_table_layout", "validate_ddl"):
            assert tool in names, f"{tool} is mounted directly by gen_job and must stay classified"

    def test_all_tools_name_excludes_non_tool_methods(self):
        """Framework plumbing and internal execute_sql dispatch helpers are not
        tools and must not appear in the surface (they leak into the saas editor
        catalog otherwise)."""
        names = set(DBFuncTool.all_tools_name())

        for method in (
            "to_function_tool",
            "available_tools",
            "close",
            "read_query",
            "execute_write",
            "execute_ddl",
            "get_table_ddl",
            "quote_sql_identifier",
        ):
            assert hasattr(DBFuncTool, method), f"{method} should still exist as a method"
            assert method not in names, f"{method} is not an agent tool and must be excluded"

    def test_all_tools_name_is_exactly_the_real_tool_surface(self):
        """Pin the SaaS catalog, including configured identity and gen_job tools."""
        assert set(DBFuncTool.all_tools_name()) == {
            # @mcp_tool()-decorated
            "search_table",
            "list_databases",
            "list_schemas",
            "list_tables",
            "describe_table",
            "execute_sql",
            "load_file_as_table",
            "plan_datasource",
            "import_database_file",
            "check_datasource_quality",
            # mounted when authoritative datasource configuration is available
            "get_datasource_identity",
            # Agent-only file export
            "export_query",
            # mounted directly by gen_job
            "transfer_query_result",
            "get_migration_capabilities",
            "suggest_table_layout",
            "validate_ddl",
        }


@pytest.mark.acceptance
class TestSqlReadOnlyDeploymentAgainstRealSqlite:
    """``agent.sql_read_only`` end-to-end against a real connector.

    The unit tests drive ``DBFuncTool`` with a mocked connector, which proves the
    branch is taken but not that the write never lands. These run the same calls
    against a real SQLite file and then assert the database is unchanged — the
    property a deployment actually depends on.
    """

    @pytest.fixture
    def db_path(self, tmp_path):
        import sqlite3

        path = tmp_path / "readonly.db"
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO t (id, name) VALUES (1, 'original')")
        conn.commit()
        conn.close()
        return path

    def _tool(self, db_path, *, sql_read_only):
        import copy

        from datus.tools.db_tools.config import SQLiteConfig
        from datus.tools.db_tools.sqlite_connector import SQLiteConnector
        from tests.conftest import load_acceptance_config

        connector = SQLiteConnector(SQLiteConfig(db_path=str(db_path)))
        # Deep-copied: hardening is one-way by design, so mutating the shared
        # acceptance config would leak a read-only posture into every test that
        # loads it afterwards.
        config = copy.deepcopy(load_acceptance_config(datasource="ssb_sqlite", home="tests"))
        if sql_read_only:
            config.harden_sql_read_only()
        return DBFuncTool(connector, agent_config=config)

    @staticmethod
    def _rows(db_path):
        import sqlite3

        conn = sqlite3.connect(db_path)
        try:
            return conn.execute("SELECT id, name FROM t ORDER BY id").fetchall()
        finally:
            conn.close()

    @staticmethod
    def _tables(db_path):
        import sqlite3

        conn = sqlite3.connect(db_path)
        try:
            return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            conn.close()

    @pytest.mark.parametrize(
        "sql",
        [
            "INSERT INTO t (id, name) VALUES (2, 'added')",
            "UPDATE t SET name = 'changed'",
            "DELETE FROM t",
            "DROP TABLE t",
            "CREATE TABLE t2 (id INT)",
            "ALTER TABLE t ADD COLUMN extra TEXT",
            "SELECT 1; DROP TABLE t",
        ],
    )
    def test_writes_are_refused_and_the_database_is_untouched(self, db_path, sql):
        tool = self._tool(db_path, sql_read_only=True)

        result = tool.execute_sql(sql)

        assert result.success == 0
        assert self._rows(db_path) == [(1, "original")]
        assert self._tables(db_path) == {"t"}

    def test_reads_still_work(self, db_path):
        tool = self._tool(db_path, sql_read_only=True)

        result = tool.execute_sql("SELECT id, name FROM t")

        assert result.success == 1

    def test_writable_pragma_is_refused(self, db_path):
        """Classifies as METADATA_SHOW but mutates the file."""
        tool = self._tool(db_path, sql_read_only=True)

        assert tool.execute_sql("PRAGMA journal_mode=WAL").success == 0

    def test_transfer_query_result_is_refused(self, db_path):
        """gen_job mounts this directly and it writes to the TARGET datasource
        without going through execute_sql."""
        tool = self._tool(db_path, sql_read_only=True)

        result = tool.transfer_query_result(source_sql="SELECT * FROM t", target_table="copy_of_t")

        assert result.success == 0
        assert "copy_of_t" not in self._tables(db_path)

    def test_the_same_writes_succeed_when_the_switch_is_off(self, db_path):
        """The gate is opt-in: without it these calls really do mutate the
        database, which is what makes the refusals above meaningful."""
        tool = self._tool(db_path, sql_read_only=False)

        assert tool.execute_sql("INSERT INTO t (id, name) VALUES (2, 'added')").success == 1
        assert self._rows(db_path) == [(1, "original"), (2, "added")]


@pytest.mark.acceptance
def test_mixed_datasource_scopes_enforce_real_sqlite_and_duckdb_reads(tmp_path, monkeypatch):
    """One tool routes two dialects while table scopes remain source-local."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import duckdb

    from datus.configuration.agent_config import DbConfig
    from datus.schemas.agent_models import SubAgentConfig
    from datus.tools.db_tools.db_manager import DBManager

    sqlite_path = tmp_path / "sqlite_source.db"
    duck_path = tmp_path / "duck_source.duckdb"
    with sqlite3.connect(sqlite_path) as connection:
        connection.execute("CREATE TABLE allowed(value TEXT)")
        connection.execute("INSERT INTO allowed VALUES ('sqlite')")
        connection.execute("CREATE TABLE secret(value TEXT)")
    with duckdb.connect(str(duck_path)) as connection:
        connection.execute("CREATE TABLE allowed(value VARCHAR)")
        connection.execute("INSERT INTO allowed VALUES ('duckdb')")
        connection.execute("CREATE TABLE secret(value VARCHAR)")
    configs = {
        "sqlite": DbConfig(type="sqlite", uri=str(sqlite_path)),
        "duck": DbConfig(type="duckdb", uri=str(duck_path)),
    }
    node = SubAgentConfig(
        scoped_context={
            "datasource": "sqlite",
            "tables": "sqlite_source.allowed",
            "tables_by_datasource": {"sqlite": "sqlite_source.allowed", "duck": "duck_source.main.allowed"},
        }
    )
    config = SimpleNamespace(
        current_datasource="sqlite",
        sql_read_only=True,
        project_name="",
        current_db_configs=lambda: configs,
        active_plugin_names=lambda: set(),
        sub_agent_config=lambda _: node,
    )
    monkeypatch.setattr("datus.tools.func_tool.database.metadata_fts_enabled", lambda _: False)
    monkeypatch.setattr("datus.tools.func_tool.database.SchemaWithValueRAG", MagicMock())
    monkeypatch.setattr("datus.tools.func_tool.database.SemanticDatasetRAG", MagicMock())
    manager = DBManager(configs)
    try:
        tool = DBFuncTool(manager, agent_config=config, sub_agent_name="ask_dashboard", read_only=True)
        for name, expected in [("sqlite", "sqlite"), ("duck", "duckdb")]:
            result = tool.read_query("SELECT value FROM allowed", datasource=name, compress=False)
            assert result.success == 1, result.error
            assert result.result == [{"value": expected}]
            denied = tool.read_query("SELECT value FROM secret", datasource=name, compress=False)
            assert denied.success == 0
            assert "outside scoped context" in denied.error
    finally:
        for name in configs:
            manager.get_conn(name).close()


@pytest.mark.acceptance
@pytest.mark.parametrize("engine", ["sqlite", "duckdb"])
def test_real_tool_concurrent_cold_connection_and_owner_eviction(tmp_path, monkeypatch, engine):
    """Full tool construction uses one cold native connector and reopens evicted files."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    import duckdb

    from datus.tools.db_tools.db_manager import DBManager
    from tests.helpers.product_acceptance import isolated_connectors, product_config

    connect = sqlite3.connect if engine == "sqlite" else duckdb.connect
    markers = {"one": 11, "two": 22, "three": 33, "four": 44}
    for name, marker in markers.items():
        with connect(str(tmp_path / f"{name}.{engine}")) as database:
            database.execute("CREATE TABLE marker(value INTEGER)")
            database.execute(f"INSERT INTO marker VALUES ({marker})")
    config = product_config(
        tmp_path / "project",
        "http://127.0.0.1:1/v1",
        datasources={
            "warehouse": {
                "type": engine,
                "path_pattern": str(tmp_path / f"*.{engine}"),
                "database": "one",
                "default": True,
            }
        },
    )
    config.current_datasource = "warehouse"
    with isolated_connectors():
        manager = DBManager(config.datasource_configs, max_connections=2)
        build = manager._build_conn
        created = []
        lock = threading.Lock()

        def observed_build(bound_config):
            connector = build(bound_config)
            with lock:
                created.append((bound_config.database, connector))
            # Keep the actual constructor's cold window open for concurrent
            # callers; construction, connect(), queries and eviction stay real.
            time.sleep(0.02)
            return connector

        monkeypatch.setattr(manager, "_build_conn", observed_build)
        tool = DBFuncTool(manager, agent_config=config, default_datasource="warehouse")
        start = threading.Barrier(4)

        def query():
            start.wait(timeout=5)
            return tool.read_query("SELECT value FROM marker", datasource="warehouse", database="two", compress=False)

        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = [future.result(timeout=10) for future in [pool.submit(query) for _ in range(4)]]
            assert all(result.success == 1 and result.result == [{"value": 22}] for result in results)
            assert sum(name == "two" for name, _ in created) == 1
            original = next(connector for name, connector in created if name == "two")
            for name in ("three", "four"):
                result = tool.read_query(
                    "SELECT value FROM marker", datasource="warehouse", database=name, compress=False
                )
                assert result.success == 1, result.error
                assert result.result == [{"value": markers[name]}]
                assert len(manager._conn_dict["warehouse"]) <= 2
            assert original.connection is None, "Owner eviction must close the real native connection"
            result = tool.read_query("SELECT value FROM marker", datasource="warehouse", database="two", compress=False)
            assert result.success == 1 and result.result == [{"value": 22}]
            assert sum(name == "two" for name, _ in created) == 2
            # Another fully initialized tool borrows the same manager. Closing
            # its peer cannot invalidate the remaining borrower's primary DB.
            shared = DBFuncTool(manager, agent_config=config, default_datasource="warehouse")
            try:
                tool.close()
                result = shared.read_query("SELECT value FROM marker", compress=False)
                assert result.success == 1 and result.result == [{"value": 11}]
            finally:
                shared.close()
        finally:
            tool.close()
            manager.close()
        assert all(connector.connection is None for _, connector in created)


@pytest.mark.acceptance
@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["report", "dashboard"])
async def test_cancelled_artifact_worker_retains_native_connection_until_save_finishes(tmp_path, monkeypatch, kind):
    """The outer model tool owns its DB operation after its awaiter is cancelled."""
    import asyncio
    import threading
    from contextlib import ExitStack
    from functools import wraps

    from datus.tools.db_tools.connection_scope import _lifetime
    from datus.tools.db_tools.db_manager import DBManager
    from datus.tools.func_tool import DashboardArtifactTools, ReportArtifactTools
    from tests.helpers.product_acceptance import isolated_connectors, product_config

    for index in range(9):
        with sqlite3.connect(tmp_path / f"db{index}.sqlite") as database:
            database.execute("CREATE TABLE marker(value INTEGER)")
    config = product_config(
        tmp_path / "project",
        "http://127.0.0.1:1/v1",
        datasources={
            "warehouse": {
                "type": "sqlite",
                "path_pattern": str(tmp_path / "*.sqlite"),
                "database": "db0",
                "default": True,
            }
        },
    )
    config.current_datasource = "warehouse"
    with isolated_connectors(), ExitStack() as cleanup:
        manager = DBManager(config.datasource_configs)
        cleanup.callback(manager.close)
        tool = DBFuncTool(manager, agent_config=config, default_datasource="warehouse")
        cleanup.callback(tool.close)
        connector = tool.connector
        connector.execute_query("SELECT 1")
        entered, release, draining, finished = (threading.Event() for _ in range(4))
        cleanup.callback(release.set)
        results = []
        leases = [manager.acquire_conn("warehouse", f"db{index}") for index in range(1, 9)]

        for lease in leases:
            cleanup.callback(lease.release)

        def hold():
            entered.set()
            assert release.wait(timeout=10)
            return 350

        connector.connection.create_function("artifact_hold", 0, hold)
        artifact_type = {"report": ReportArtifactTools, "dashboard": DashboardArtifactTools}[kind]
        artifact = artifact_type(agent_config=config, db_func_tool=tool)
        start = getattr(artifact, {"report": "start_new_report", "dashboard": "start_new_dashboard"}[kind])
        assert start("resource", "Resource lifetime", "Verify a native query lifetime").success == 1
        name = {"report": "save_query", "dashboard": "save_query_template"}[kind]
        save = getattr(artifact_type, name)

        @wraps(save)
        def observe_save(self, *args, **kwargs):
            try:
                result = save(self, *args, **kwargs)
                results.append(result)
                return result
            finally:
                finished.set()

        monkeypatch.setattr(artifact_type, name, observe_save)
        condition = _lifetime(tool).condition
        wait = condition.wait

        def observe_drain(timeout=None):
            draining.set()
            return wait(timeout)

        monkeypatch.setattr(condition, "wait", observe_drain)
        arguments = {
            "name": "total",
            "goal": "Compute total",
            "hypothesis": "The total is 350",
            "fallback_reason": "The isolated datasource has no semantic metric.",
            **{
                "report": {"sql": "SELECT artifact_hold() AS total"},
                "dashboard": {"sql_template": "-- @datus-params\nSELECT artifact_hold() AS total", "sample_params": {}},
            }[kind],
        }
        function = trans_to_function_tool(getattr(artifact, name), strict_mode=False)
        invocation = asyncio.create_task(function.on_invoke_tool(None, json.dumps(arguments)))
        closing = None
        try:
            assert await asyncio.to_thread(entered.wait, 5), [result.model_dump() for result in results]
            invocation.cancel()
            with pytest.raises(asyncio.CancelledError):
                await invocation
            closing = asyncio.create_task(asyncio.to_thread(tool.close))
            assert await asyncio.to_thread(draining.wait, 5)
            assert closing.done() is False
            assert connector in manager._conn_dict["warehouse"].values()
            release.set()
            await asyncio.wait_for(closing, timeout=5)
            assert await asyncio.to_thread(finished.wait, 5)
            assert len(results) == 1
            assert results[0].success == 1, results[0].error
            assert results[0].result["preview_rows"] == [{"total": 350}]
            # Eight other active leases leave this as the only eviction
            # candidate. It can close only after the native artifact save.
            assert connector.connection is None
        finally:
            release.set()
            invocation.cancel()
            await asyncio.gather(invocation, *([closing] if closing is not None else []), return_exceptions=True)
            await asyncio.to_thread(tool.close)
            for lease in leases:
                lease.release()
            await asyncio.to_thread(manager.close)


@pytest.mark.acceptance
@pytest.mark.parametrize("relations", ["private.payroll CROSS JOIN payroll", "payroll CROSS JOIN private.payroll"])
def test_cte_name_collision_cannot_hide_attached_sqlite_table(relations):
    from datus.tools.db_tools.config import SQLiteConfig
    from datus.tools.db_tools.sqlite_connector import SQLiteConnector

    connector = SQLiteConnector(SQLiteConfig(db_path=":memory:", database_name="main"))
    try:
        connector.connect()
        connector.connection.executescript(
            "CREATE TABLE orders (id INTEGER); INSERT INTO orders VALUES (1);"
            "ATTACH DATABASE ':memory:' AS private;"
            "CREATE TABLE private.payroll (salary INTEGER); INSERT INTO private.payroll VALUES (9000);"
        )
        sql = f"WITH payroll AS (SELECT 1 AS x) SELECT private.payroll.salary FROM {relations}"
        # This is executable SQL, not an ambiguous-name parse rejection.
        assert connector.connection.execute(sql).fetchone()[0] == 9000
        tool = DBFuncTool(connector, scoped_tables={"main.orders"})
        ordinary = tool.read_query("SELECT salary FROM private.payroll")
        collision = tool.read_query(sql)
        assert ordinary.success == 0 and "outside scoped context" in ordinary.error
        assert collision.success == 0 and "outside scoped context" in collision.error
        allowed = tool.read_query(
            "WITH orders AS (SELECT 1 AS x) SELECT main.orders.id FROM main.orders CROSS JOIN orders"
        )
        assert allowed.success == 1, allowed.error
    finally:
        connector.close()


@pytest.mark.acceptance
def test_sqlite_implicit_recursive_cte_keeps_qualified_physical_references_scoped():
    from datus.tools.db_tools.config import SQLiteConfig
    from datus.tools.db_tools.sqlite_connector import SQLiteConnector

    connector = SQLiteConnector(SQLiteConfig(db_path=":memory:", database_name="main"))
    try:
        connector.connect()
        connector.connection.executescript("CREATE TABLE seq (n INTEGER); INSERT INTO seq VALUES (1);")
        tool = DBFuncTool(connector, scoped_tables={"main.allowed"})
        recursive = "WITH seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM seq WHERE n<3) SELECT * FROM seq"
        assert [row[0] for row in connector.connection.execute(recursive)] == [1, 2, 3]
        allowed = tool.read_query(recursive)
        assert allowed.success == 1, allowed.error
        physical = "WITH seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM main.seq WHERE n<3) SELECT * FROM seq"
        assert [row[0] for row in connector.connection.execute(physical)] == [1, 2]
        denied = tool.read_query(physical)
        assert denied.success == 0 and "outside scoped context" in denied.error
    finally:
        connector.close()
