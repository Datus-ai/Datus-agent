"""
Test cases for DBFuncTool class in datus/tools/tools.py
"""

import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from datus.tools.db_tools import BaseSqlConnector, connector_registry
from datus.tools.func_tool import DBFuncTool
from datus.tools.func_tool.base import FuncToolResult
from datus.utils.constants import DBType

_CONNECTOR_REGISTRY_SNAPSHOT_ATTRS = ("_capabilities", "_uri_builders", "_context_resolvers")


def _snapshot_connector_registry():
    return {
        attr: {k: (set(v) if isinstance(v, set) else v) for k, v in getattr(connector_registry, attr).items()}
        for attr in _CONNECTOR_REGISTRY_SNAPSHOT_ATTRS
    }


def _restore_connector_registry(snapshots):
    for attr, saved in snapshots.items():
        live = getattr(connector_registry, attr)
        live.clear()
        live.update(saved)


@pytest.fixture(autouse=True)
def _register_test_capabilities():
    """Ensure test dialects have capabilities registered in the registry."""
    snapshots = _snapshot_connector_registry()
    connector_registry.register_handlers(
        "postgresql",
        capabilities={"database", "schema"},
    )
    connector_registry.register_handlers(
        "snowflake",
        capabilities={"database", "schema"},
    )
    try:
        yield
    finally:
        _restore_connector_registry(snapshots)


class FakeRecordBatch:
    """Minimal Arrow-like table for select/to_pylist behavior in tests."""

    def __init__(self, rows):
        self._rows = rows

    def select(self, fields):
        selected = [{field: row.get(field) for field in fields} for row in self._rows]
        return FakeRecordBatch(selected)

    def to_pylist(self):
        return list(self._rows)


@pytest.fixture
def mock_connector():
    """Create a mock database connector."""
    # Don't use spec= since we need methods not in BaseSqlConnector base class
    connector = Mock()
    connector.dialect = "postgresql"
    connector.catalog_name = ""
    connector.database_name = "db1"
    connector.schema_name = "schema1"

    # Setup mock return values
    connector.get_databases.return_value = ["db1", "db2"]
    connector.get_schemas.return_value = ["schema1", "schema2"]
    connector.get_tables.return_value = ["users", "orders"]
    connector.get_views.return_value = ["user_view", "order_view"]
    connector.get_materialized_views.return_value = ["sales_mv"]
    connector.get_schema.return_value = [
        {"name": "id", "type": "integer", "comment": ""},
        {"name": "name", "type": "varchar", "comment": ""},
    ]

    # Mock execute_query result
    mock_query_result = Mock()
    mock_query_result.success = True
    mock_query_result.sql_return = [{"id": 1, "name": "test"}]
    connector.execute_query.return_value = mock_query_result

    return connector


@pytest.fixture
def db_func_tool(mock_connector):
    """Create a DBFuncTool instance with mocked connector."""
    return DBFuncTool(mock_connector)


@pytest.fixture
def scoped_db_func_tool(mock_connector):
    """Create a DBFuncTool instance with scoped tables."""
    return DBFuncTool(
        mock_connector,
        scoped_tables={"db1.schema1.orders", "db1.schema1.user_view", "db2.*.orders", "*.schema1.*"},
    )


class TestDBFuncTool:
    """Test cases for DBFuncTool class."""

    def test_initialization(self, db_func_tool, mock_connector):
        """Test that DBFuncTool initializes correctly."""
        assert db_func_tool.connector == mock_connector
        assert hasattr(db_func_tool, "compressor")

    def test_available_tools(self, db_func_tool, mock_connector):
        """Test that available_tools returns correct tools based on dialect."""
        tools = db_func_tool.available_tools()

        # Should have base tools plus dialect-specific tools
        expected_tool_count = 4  # list_tables, describe_table, execute_sql, export_query
        if connector_registry.support_database(mock_connector.dialect):
            expected_tool_count += 1
        if connector_registry.support_schema(mock_connector.dialect):
            expected_tool_count += 1

        assert len(tools) == expected_tool_count

        # Verify tool names
        tool_names = {tool.name for tool in tools}
        expected_base_tools = {"list_tables", "describe_table", "execute_sql", "export_query"}

        assert expected_base_tools.issubset(tool_names)
        # Tool presence must exactly match dialect dispatch — no silent branch skipping.
        supports_databases = connector_registry.support_database(mock_connector.dialect)
        supports_schemas = connector_registry.support_schema(mock_connector.dialect)
        assert ("list_databases" in tool_names) is supports_databases
        assert ("list_schemas" in tool_names) is supports_schemas
        assert "search_table" not in tool_names

    def test_list_databases_success(self, db_func_tool, mock_connector):
        """Test successful list_databases execution."""
        result = db_func_tool.list_databases(catalog="test_catalog", include_sys=True)

        assert isinstance(result, FuncToolResult)
        assert result.success == 1
        assert result.error is None
        assert result.result == ["db1", "db2"]

        mock_connector.get_databases.assert_called_once_with("", include_sys=True)

    def test_list_databases_default_params(self, db_func_tool, mock_connector):
        """Test list_databases with default parameters."""
        result = db_func_tool.list_databases()

        assert result.success == 1
        mock_connector.get_databases.assert_called_once_with("", include_sys=False)

    def test_list_databases_failure(self, db_func_tool, mock_connector):
        """Test list_databases with exception."""
        mock_connector.get_databases.side_effect = Exception("Database retrieval failed")

        result = db_func_tool.list_databases()

        assert result.success == 0
        assert "Database retrieval failed" in result.error

    def test_list_schemas_success(self, db_func_tool, mock_connector):
        """Test successful list_schemas execution."""
        result = db_func_tool.list_schemas(catalog="test_catalog", database="test_db", include_sys=True)

        assert isinstance(result, FuncToolResult)
        assert result.success == 1
        assert result.error is None
        assert result.result == ["schema1", "schema2"]

        mock_connector.get_schemas.assert_called_once_with("", "test_db", include_sys=True)

    def test_list_schemas_default_params(self, db_func_tool, mock_connector):
        """Test list_schemas with default parameters."""
        result = db_func_tool.list_schemas()

        assert result.success == 1
        mock_connector.get_schemas.assert_called_once_with("", "", include_sys=False)

    def test_list_schemas_failure(self, db_func_tool, mock_connector):
        """Test list_schemas with exception."""
        mock_connector.get_schemas.side_effect = Exception("Schema retrieval failed")

        result = db_func_tool.list_schemas()

        assert result.success == 0
        assert "Schema retrieval failed" in result.error

    def test_list_tables_success_with_views(self, db_func_tool, mock_connector):
        """Test successful list_tables execution including views."""
        result = db_func_tool.list_tables(
            catalog="test_catalog", database="test_db", schema_name="test_schema", include_views=True
        )

        assert isinstance(result, FuncToolResult)
        assert result.success == 1
        assert result.error is None

        # Should include tables, views, and materialized views
        expected_result = [
            {"type": "table", "qualified_name": "users"},
            {"type": "table", "qualified_name": "orders"},
            {"type": "view", "qualified_name": "user_view"},
            {"type": "view", "qualified_name": "order_view"},
            {"type": "materialized_view", "qualified_name": "sales_mv"},
        ]

        assert len(result.result) == len(expected_result)

        # Verify tables were called
        mock_connector.get_tables.assert_called_once_with("", "test_db", "test_schema")
        mock_connector.get_views.assert_called_once_with("", "test_db", "test_schema")
        mock_connector.get_materialized_views.assert_called_once_with("", "test_db", "test_schema")

    def test_list_tables_with_scope(self, scoped_db_func_tool):
        """Scoped tables should filter combined list of tables and views."""
        result = scoped_db_func_tool.list_tables(include_views=True)

        assert result.success == 1
        assert [item["qualified_name"] for item in result.result] == [
            "users",
            "orders",
            "user_view",
            "order_view",
            "sales_mv",
        ]

    def test_list_databases_respects_scope(self, scoped_db_func_tool, mock_connector):
        """list_databases should honor scoped table restrictions."""
        result = scoped_db_func_tool.list_databases()

        assert result.success == 1
        assert result.result == ["db1", "db2"]
        mock_connector.get_databases.assert_called_once_with("", include_sys=False)

    def test_list_schemas_respects_scope(self, scoped_db_func_tool, mock_connector):
        """list_schemas should honor scoped table restrictions."""
        result = scoped_db_func_tool.list_schemas(database="db1")

        assert result.success == 1
        assert result.result == ["schema1"]
        mock_connector.get_schemas.assert_called_once_with("", "db1", include_sys=False)

    def test_list_schemas_wildcard_allows_other_database(self, scoped_db_func_tool, mock_connector):
        """Wildcard entries should allow schemas for additional databases."""
        mock_connector.get_schemas.reset_mock()
        mock_connector.get_schemas.return_value = ["schema1", "schema2"]

        result = scoped_db_func_tool.list_schemas(database="db2")

        assert result.success == 1
        assert result.result == ["schema1", "schema2"]
        mock_connector.get_schemas.assert_called_once_with("", "db2", include_sys=False)

    def test_list_databases_wildcard_scope_allows_multiple(self):
        """Wildcard scopes should permit every matching database."""
        connector = Mock(spec=BaseSqlConnector)
        connector.dialect = "postgresql"
        connector.catalog_name = ""
        connector.database_name = "db1"
        connector.schema_name = "schema1"
        connector.get_databases.return_value = ["db1", "analytics"]

        tool = DBFuncTool(connector, scoped_tables={"*.schema1.orders"})

        result = tool.list_databases()
        assert result.success == 1
        assert result.result == ["db1", "analytics"]
        connector.get_databases.assert_called_once_with("", include_sys=False)

    def test_list_databases_wildcard_scope_filters_non_matching(self):
        """Wildcard scopes should drop databases that do not match."""
        connector = Mock(spec=BaseSqlConnector)
        connector.dialect = "postgresql"
        connector.catalog_name = ""
        connector.database_name = "db1"
        connector.schema_name = "schema1"
        connector.get_databases.return_value = ["db1", "sales", "analytics"]

        tool = DBFuncTool(connector, scoped_tables={"db*.schema1.orders"})

        result = tool.list_databases()
        assert result.success == 1
        assert result.result == ["db1"]
        connector.get_databases.assert_called_once_with("", include_sys=False)

    def test_list_schemas_wildcard_scope(self):
        """Wildcard scopes should retain every schema for the matched database."""
        connector = Mock()
        connector.dialect = "postgresql"
        connector.catalog_name = ""
        connector.database_name = "db1"
        connector.schema_name = "schema1"

        def fake_schemas(_catalog, database, include_sys=False):
            return ["schema1", "schema2"] if database == "db1" else ["other"]

        connector.get_schemas.side_effect = fake_schemas

        tool = DBFuncTool(connector, scoped_tables={"db1.*.orders"})

        result = tool.list_schemas(database="db1")
        assert result.success == 1
        assert result.result == ["schema1", "schema2"]
        connector.get_schemas.assert_called_once_with("", "db1", include_sys=False)

    def test_list_schemas_wildcard_scope_filters_non_matching(self):
        """Wildcard scopes should return empty when the database is out of scope."""
        connector = Mock()
        connector.dialect = "postgresql"
        connector.catalog_name = ""
        connector.database_name = "db1"
        connector.schema_name = "schema1"
        connector.get_schemas.return_value = ["schema3"]

        tool = DBFuncTool(connector, scoped_tables={"db1.schema*.orders"})

        result = tool.list_schemas(database="reports")
        assert result.success == 1
        assert result.result == []
        connector.get_schemas.assert_not_called()

    def test_list_tables_wildcard_scope_filters_by_schema(self):
        """Wildcard scopes should allow matching schemas and exclude others."""
        connector = Mock()
        connector.dialect = "postgresql"
        connector.catalog_name = ""
        connector.database_name = "db1"
        connector.schema_name = "schema1"

        def fake_tables(_catalog, _database, schema):
            return ["orders", "users"] if schema == "schema1" else ["misc"]

        def fake_views(_catalog, _database, schema):
            return ["view1"] if schema == "schema1" else ["view_misc"]

        def fake_materialized_views(_catalog, _database, schema):
            return ["mv1"] if schema == "schema1" else ["mv_misc"]

        connector.get_tables.side_effect = fake_tables
        connector.get_views.side_effect = fake_views
        connector.get_materialized_views.side_effect = fake_materialized_views

        tool = DBFuncTool(connector, scoped_tables={"*.schema1.*"})

        allowed = tool.list_tables(database="analytics", schema_name="schema1", include_views=True)
        assert allowed.success == 1
        assert [entry["qualified_name"] for entry in allowed.result] == ["orders", "users", "view1", "mv1"]
        connector.get_tables.assert_called_with("", "analytics", "schema1")
        connector.get_views.assert_called_with("", "analytics", "schema1")
        connector.get_materialized_views.assert_called_with("", "analytics", "schema1")

        connector.get_tables.reset_mock()
        connector.get_views.reset_mock()
        connector.get_materialized_views.reset_mock()

        blocked = tool.list_tables(database="analytics", schema_name="schema2", include_views=True)
        assert blocked.success == 1
        assert blocked.result == []
        connector.get_tables.assert_called_once_with("", "analytics", "schema2")
        connector.get_views.assert_called_once_with("", "analytics", "schema2")
        connector.get_materialized_views.assert_called_once_with("", "analytics", "schema2")

    def test_list_tables_wildcard_scope_filters_non_matching_database(self):
        """Wildcard scopes should filter out tables from databases outside scope."""
        connector = Mock()
        connector.dialect = "postgresql"
        connector.catalog_name = ""
        connector.database_name = "db1"
        connector.schema_name = "schema1"
        connector.get_tables.return_value = ["orders"]
        connector.get_views.return_value = []
        connector.get_materialized_views.return_value = []

        tool = DBFuncTool(connector, scoped_tables={"db1.*.orders"})

        result = tool.list_tables(database="inventory", schema_name="schema1")
        assert result.success == 1
        assert result.result == []
        connector.get_tables.assert_called_once_with("", "inventory", "schema1")
        connector.get_views.assert_called_once_with("", "inventory", "schema1")
        connector.get_materialized_views.assert_called_once_with("", "inventory", "schema1")

    def test_list_tables_without_views(self, db_func_tool, mock_connector):
        """Test list_tables execution excluding views."""
        result = db_func_tool.list_tables(include_views=False)

        assert result.success == 1

        # Should only include tables, no views
        table_results = [item for item in result.result if item["type"] == "table"]
        view_results = [item for item in result.result if item["type"] != "table"]

        assert len(table_results) == 2  # users, orders
        assert len(view_results) == 0

        # Views methods should not be called
        mock_connector.get_views.assert_not_called()
        mock_connector.get_materialized_views.assert_not_called()

    def test_list_tables_view_methods_not_implemented(self, db_func_tool, mock_connector):
        """Test list_tables when view methods are not implemented."""
        # Make view methods raise NotImplementedError
        mock_connector.get_views.side_effect = NotImplementedError("Views not supported")
        mock_connector.get_materialized_views.side_effect = AttributeError("Method not available")

        result = db_func_tool.list_tables(include_views=True)

        # Should still succeed with just tables
        assert result.success == 1
        assert len(result.result) == 2  # Only tables

        # Both view methods should have been attempted
        mock_connector.get_views.assert_called()
        mock_connector.get_materialized_views.assert_called()

    def test_list_tables_failure(self, db_func_tool, mock_connector):
        """Test list_tables with exception."""
        mock_connector.get_tables.side_effect = Exception("Table retrieval failed")

        result = db_func_tool.list_tables()

        assert result.success == 0
        assert "Table retrieval failed" in result.error

    def test_search_table_without_schema_rag(self, db_func_tool):
        """search_table should report unavailable when schema storage is missing."""
        result = db_func_tool.search_table("customer data")

        assert result.success == 0
        assert "unavailable" in (result.error or "")

    def test_describe_table_success(self, db_func_tool, mock_connector):
        """Test successful describe_table execution."""
        result = db_func_tool.describe_table(
            table_name="users", catalog="test_catalog", database="test_db", schema_name="test_schema"
        )

        assert isinstance(result, FuncToolResult)
        assert result.success == 1
        assert result.error is None
        assert isinstance(result.result, dict)
        assert "columns" in result.result
        assert len(result.result["columns"]) == 2  # Two columns
        assert result.result["columns"][0]["name"] == "id"

        mock_connector.get_schema.assert_called_once_with(
            catalog_name="", database_name="test_db", schema_name="test_schema", table_name="users"
        )

    def test_describe_table_scope_validation(self, mock_connector):
        """describe_table should block tables outside scoped set."""
        tool = DBFuncTool(mock_connector, scoped_tables={"db1.schema1.orders"})

        allowed = tool.describe_table(table_name="orders")
        assert allowed.success == 1
        # Fix: coordinate now propagates connector defaults (database_name="db1", schema_name="schema1")
        mock_connector.get_schema.assert_called_once_with(
            catalog_name="", database_name="db1", schema_name="schema1", table_name="orders"
        )

        mock_connector.get_schema.reset_mock()

        denied = tool.describe_table(table_name="users")
        assert denied.success == 0
        assert "users" in (denied.error or "")
        mock_connector.get_schema.assert_not_called()

    @pytest.mark.parametrize(
        "scoped_entry, kwargs",
        [
            ("db1.schema1.orders", {}),
            ('db1."schema1"."orders"', {}),
            ("*.*.orders", {}),
            ("db1.*.orders", {}),
            ("*.schema1.orders", {}),
        ],
    )
    def test_describe_table_scope_variants_allow(self, mock_connector, scoped_entry, kwargs):
        """Different scoped table formats should still authorize describe_table calls."""
        mock_connector.get_schema.reset_mock()
        tool = DBFuncTool(mock_connector, scoped_tables={scoped_entry})

        result = tool.describe_table(table_name="orders", **kwargs)

        assert result.success == 1
        mock_connector.get_schema.assert_called_once()

    def test_describe_table_default_params(self, db_func_tool, mock_connector):
        """Test describe_table with default parameters."""
        result = db_func_tool.describe_table(table_name="users")

        assert result.success == 1
        # Fix: coordinate now propagates connector defaults (database_name="db1", schema_name="schema1")
        mock_connector.get_schema.assert_called_once_with(
            catalog_name="", database_name="db1", schema_name="schema1", table_name="users"
        )

    def test_describe_table_failure(self, db_func_tool, mock_connector):
        """Test describe_table with exception."""
        mock_connector.get_schema.side_effect = Exception("Schema retrieval failed")

        result = db_func_tool.describe_table(table_name="nonexistent")

        assert result.success == 0
        assert "Schema retrieval failed" in result.error

    def test_describe_table_includes_semantic_details(self, db_func_tool, mock_connector):
        """Semantic model details should enrich describe_table output."""
        db_func_tool.has_semantic_datasets = True
        db_func_tool._semantic_datasets = Mock()
        db_func_tool._semantic_datasets.get_table_projection.return_value = {
            "semantic_model_name": "orders_model",
            "dataset_name": "orders",
            "source_table": "orders",
            "description": "Orders semantic model",
            "fields": [{"name": "customer_id", "expr": "customer_id", "is_dimension": True}],
            "relationships": [],
            "alternatives": [],
        }

        result = db_func_tool.describe_table(table_name="orders")

        assert result.success == 1
        # describe_table returns 'table' key for semantic model info
        table_info = result.result.get("table", {})
        assert table_info.get("description") == "Orders semantic model"
        mock_connector.get_schema.assert_called_once()

    def test_read_query_success(self, db_func_tool, mock_connector):
        """Test successful read_query execution."""
        result = db_func_tool.read_query("SELECT * FROM users")

        assert isinstance(result, FuncToolResult)
        assert result.success == 1
        assert result.error is None
        assert result.result["original_rows"] == 1
        assert result.result["original_columns"] == ["id", "name"]
        assert result.result["compression_type"] == "none"

        mock_connector.execute_query.assert_called_once_with("SELECT * FROM users", result_format="list")

    def test_read_query_snowflake_uses_arrow(self, db_func_tool, mock_connector):
        """Snowflake dialect should request Arrow results."""
        mock_connector.dialect = "snowflake"
        mock_query_result = Mock()
        mock_query_result.success = True
        mock_query_result.sql_return = [{"id": 1}]
        mock_connector.execute_query.return_value = mock_query_result

        result = db_func_tool.read_query("SELECT * FROM snowflake_table")

        assert result.success == 1
        mock_connector.execute_query.assert_called_once_with("SELECT * FROM snowflake_table", result_format="arrow")

    def test_read_query_query_failure(self, db_func_tool, mock_connector):
        """Test read_query when query execution fails."""
        mock_query_result = Mock()
        mock_query_result.success = False
        mock_query_result.error = "Syntax error"
        mock_connector.execute_query.return_value = mock_query_result

        result = db_func_tool.read_query("SELECT * FROM")

        assert result.success == 0
        assert "Syntax error" in result.error
        assert result.result is None
        mock_connector.execute_query.assert_called_once_with("SELECT * FROM", result_format="list")

    def test_read_query_execution_failure(self, db_func_tool, mock_connector):
        """Test read_query with execution exception."""
        mock_connector.execute_query.side_effect = Exception("Connection failed")

        result = db_func_tool.read_query("SELECT * FROM users")

        assert result.success == 0
        assert "Connection failed" in result.error
        assert result.result is None
        mock_connector.execute_query.assert_called_once_with("SELECT * FROM users", result_format="list")

    def test_read_query_rejects_multi_statement(self, db_func_tool, mock_connector):
        """Multi-statement SQL must be rejected to prevent read-only bypass."""
        result = db_func_tool.read_query("SELECT 1; DELETE FROM users")
        assert result.success == 0
        assert "Multi-statement" in result.error
        mock_connector.execute_query.assert_not_called()

    def test_read_query_rejects_writable_pragma(self, db_func_tool, mock_connector):
        """Writable PRAGMA statements must be rejected in read-only mode."""
        result = db_func_tool.read_query("PRAGMA journal_mode=WAL")
        assert result.success == 0
        assert "PRAGMA" in result.error
        mock_connector.execute_query.assert_not_called()

    def test_read_query_allows_readonly_pragma(self, db_func_tool, mock_connector):
        """Read-only PRAGMAs (no assignment) should be allowed."""
        mock_connector.execute_query.return_value = Mock(success=True, sql_return=[{"journal_mode": "wal"}])
        result = db_func_tool.read_query("PRAGMA journal_mode")
        assert result.success == 1

    def test_read_query_allows_trailing_semicolon(self, db_func_tool, mock_connector):
        """A single statement with trailing semicolon should be allowed."""
        mock_connector.execute_query.return_value = Mock(success=True, sql_return=[{"id": 1}])
        result = db_func_tool.read_query("SELECT * FROM users;")
        assert result.success == 1

    def test_read_query_allows_semicolon_inside_string_literal(self, db_func_tool, mock_connector):
        """Semicolons inside string literals should not be treated as statement separators."""
        mock_connector.execute_query.return_value = Mock(success=True, sql_return=[{"x": ";"}])
        result = db_func_tool.read_query("SELECT ';' AS x")
        assert result.success == 1

    def test_read_query_respects_scope(self, scoped_db_func_tool, mock_connector):
        """Scoped tool should reject SQL referencing out-of-scope tables."""
        result = scoped_db_func_tool.read_query("SELECT * FROM db1.schema2.secret_data")
        assert result.success == 0
        assert "outside scoped context" in result.error
        mock_connector.execute_query.assert_not_called()

    def test_read_query_allows_in_scope_tables(self, scoped_db_func_tool, mock_connector):
        """Scoped tool should allow SQL on in-scope tables."""
        result = scoped_db_func_tool.read_query("SELECT * FROM db1.schema1.orders")
        assert result.success == 1
        mock_connector.execute_query.assert_called_once()

    @pytest.mark.parametrize("sql", ["SHOW TABLES", "SHOW MATERIALIZED VIEWS", "SHOW TABLE STATUS"])
    def test_read_query_rejects_listings_with_scope(self, scoped_db_func_tool, mock_connector, sql):
        result = scoped_db_func_tool.read_query(sql)
        assert result.success == 0
        assert "list_tables" in result.error and "describe_table" in result.error
        mock_connector.execute_query.assert_not_called()

    @pytest.mark.parametrize(
        "sql",
        [
            "SHOW TABLES",
            "SHOW CREATE TABLE hr.salary",
            "SHOW DATABASES",
            "SHOW MATERIALIZED VIEWS",
            "SHOW TABLE STATUS",
        ],
    )
    def test_read_query_allows_show_without_scope(self, db_func_tool, mock_connector, sql):
        result = db_func_tool.read_query(sql)
        assert result.success == 1, result.error
        mock_connector.execute_query.assert_called_once()

    @pytest.mark.parametrize(
        "sql",
        [
            "SHOW CREATE TABLE sales.orders",
            "SHOW COLUMNS FROM sales.orders LIKE 'phone'",
            "SHOW FULL COLUMNS FROM orders FROM sales LIKE 'phone'",
            "SHOW FIELDS FROM sales.orders LIKE 'phone%'",
            "SHOW INDEX FROM orders IN sales WHERE x IN (SELECT y FROM sales.items)",
            "SHOW COLUMNS FROM sales.orders WHERE x IN (SELECT y FROM sales.items); -- filter",
        ],
    )
    def test_read_query_executes_in_scope_metadata(self, monkeypatch, mock_connector, sql):
        monkeypatch.setitem(connector_registry._capabilities, "mysql", {"database"})
        mock_connector.dialect = "mysql"
        result = DBFuncTool(mock_connector, scoped_tables={"sales.*"}).read_query(sql)
        assert result.success == 1, result.error
        mock_connector.execute_query.assert_called_once()

    @pytest.mark.parametrize(
        "sql",
        [
            "SHOW CREATE TABLE hr.salary",
            "SHOW COLUMNS FROM hr.salary",
            "SHOW COLUMNS FROM hr.salary LIKE 'phone'",
            "SHOW COLUMNS IN sales.orders WHERE x IN (SELECT y FROM hr.salary)",
            "SHOW INDEXES FROM salary FROM hr WHERE x IN (SELECT y FROM sales.orders)",
            "SHOW KEYS IN sales.orders WHERE x IN (SELECT y FROM hr.salary)",
            "SHOW COLUMNS FROM salary FROM hr",
            "SHOW COLUMNS FROM hr.salary WHERE x IN (SELECT y FROM sales.orders)",
            "SHOW COLUMNS FROM sales.orders WHERE x IN (SELECT y FROM hr.salary)",
        ],
    )
    def test_read_query_blocks_out_of_scope_metadata(self, monkeypatch, mock_connector, sql):
        monkeypatch.setitem(connector_registry._capabilities, "mysql", {"database"})
        mock_connector.dialect = "mysql"
        result = DBFuncTool(mock_connector, scoped_tables={"sales.*"}).read_query(sql)
        assert result.success == 0
        assert "hr.salary" in result.error
        mock_connector.execute_query.assert_not_called()

    def test_read_query_no_scope_allows_any_query(self, db_func_tool, mock_connector):
        """Unscoped tool should allow queries on any table."""
        result = db_func_tool.read_query("SELECT * FROM any_table")
        assert result.success == 1
        mock_connector.execute_query.assert_called_once()

    def test_read_query_scope_rejects_join_with_out_of_scope_table(self, scoped_db_func_tool, mock_connector):
        """Scoped tool should reject SQL when any joined table is out of scope."""
        result = scoped_db_func_tool.read_query(
            "SELECT o.id FROM db1.schema1.orders o JOIN db1.schema2.secrets s ON o.id = s.order_id"
        )
        assert result.success == 0
        assert "outside scoped context" in result.error
        mock_connector.execute_query.assert_not_called()

    def test_get_table_ddl_success(self, db_func_tool, mock_connector):
        """get_table_ddl should return connector DDL info."""
        mock_connector.get_tables_with_ddl.return_value = [
            {"identifier": "db1.schema1.orders", "definition": "CREATE TABLE orders (...)"},
        ]

        result = db_func_tool.get_table_ddl("orders")

        assert result.success == 1
        assert result.result["identifier"] == "db1.schema1.orders"
        mock_connector.get_tables_with_ddl.assert_called_once_with(
            catalog_name="", database_name="db1", schema_name="schema1", tables=["orders"]
        )

    def test_get_table_ddl_not_found(self, db_func_tool, mock_connector):
        """Empty DDL responses should surface as errors."""
        mock_connector.get_tables_with_ddl.return_value = []

        result = db_func_tool.get_table_ddl("missing")

        assert result.success == 0
        assert "not found" in (result.error or "").lower()

    def test_get_table_ddl_scope_violation(self, mock_connector):
        """Scoped tables should block DDL retrieval outside the allowed set."""
        mock_connector.get_tables_with_ddl.return_value = [
            {"identifier": "db1.schema1.orders", "definition": "CREATE TABLE orders (...)"}
        ]
        tool = DBFuncTool(mock_connector, scoped_tables={"db1.schema1.orders"})

        denied = tool.get_table_ddl("users")

        assert denied.success == 0
        assert "outside the scoped context" in (denied.error or "")
        mock_connector.get_tables_with_ddl.assert_not_called()

    def test_get_table_ddl_failure(self, db_func_tool, mock_connector):
        """Connector exceptions should propagate as tool errors."""
        mock_connector.get_tables_with_ddl.side_effect = Exception("DDL fetch failed")

        result = db_func_tool.get_table_ddl("orders")

        assert result.success == 0
        assert "DDL fetch failed" in (result.error or "")

    def test_catalog_scoped_tables_filter_results(self, monkeypatch):
        """Catalog-qualified scopes should restrict databases, schemas, and tables."""
        from datus_db_core import connector_registry

        monkeypatch.setitem(connector_registry._capabilities, "test_catalogdb", {"catalog", "database", "schema"})

        connector = Mock()
        connector.dialect = "test_catalogdb"
        connector.catalog_name = "cat1"
        connector.database_name = "analytics"
        connector.schema_name = "public"

        connector.get_databases.return_value = ["analytics", "sales"]
        connector.get_schemas.return_value = ["public", "marketing"]

        def fake_tables(_catalog, _database, schema):
            if schema == "public":
                return ["orders", "users"]
            return ["history"]

        connector.get_tables.side_effect = fake_tables
        connector.get_views.return_value = []
        connector.get_materialized_views.return_value = []

        tool = DBFuncTool(connector, scoped_tables={"cat1.analytics.public.orders"})

        allowed_db = tool.list_databases()
        assert allowed_db.result == ["analytics"]

        connector.get_databases.assert_called_with("", include_sys=False)
        connector.get_databases.reset_mock()

        blocked_db = tool.list_databases(catalog="cat2")
        assert blocked_db.result == []
        connector.get_databases.assert_called_once_with("cat2", include_sys=False)

        allowed_schema = tool.list_schemas(catalog="cat1", database="analytics")
        assert allowed_schema.result == ["public"]

        blocked_schema = tool.list_schemas(catalog="cat1", database="sales")
        assert blocked_schema.result == []

        allowed_tables = tool.list_tables(catalog="cat1", database="analytics", schema_name="public")
        assert [entry["qualified_name"] for entry in allowed_tables.result] == ["orders"]

        blocked_tables = tool.list_tables(catalog="cat1", database="analytics", schema_name="marketing")
        assert blocked_tables.result == []

    def test_snowflake_tool_schema_does_not_expose_catalog(self):
        connector = Mock()
        connector.dialect = "snowflake"
        connector.catalog_name = ""
        connector.database_name = "analytics"
        connector.schema_name = "public"

        tool = DBFuncTool(connector)
        tools_by_name = {item.name: item for item in tool.available_tools()}

        for tool_name in ("list_databases", "list_schemas", "list_tables", "describe_table"):
            assert "catalog" not in tools_by_name[tool_name].params_json_schema.get("properties", {})

    def test_snowflake_catalog_argument_aliases_to_database_for_describe_table(self):
        connector = Mock()
        connector.dialect = "snowflake"
        connector.catalog_name = ""
        connector.database_name = "SNOWFLAKE_SAMPLE_DATA"
        connector.schema_name = ""
        connector.get_schema.return_value = [{"name": "C_CUSTOMER_SK", "type": "NUMBER(38,0)", "comment": ""}]

        tool = DBFuncTool(connector)
        result = tool.describe_table(
            table_name="CUSTOMER",
            catalog="SNOWFLAKE_SAMPLE_DATA",
            schema_name="TPCDS_SF10TCL",
        )

        assert result.success == 1
        connector.get_schema.assert_called_once_with(
            catalog_name="",
            database_name="SNOWFLAKE_SAMPLE_DATA",
            schema_name="TPCDS_SF10TCL",
            table_name="CUSTOMER",
        )

    def test_snowflake_catalog_argument_aliases_to_database_for_listing_tools(self):
        connector = Mock()
        connector.dialect = "snowflake"
        connector.catalog_name = ""
        connector.database_name = "SNOWFLAKE_SAMPLE_DATA"
        connector.schema_name = ""
        connector.get_schemas.return_value = ["TPCDS_SF10TCL"]
        connector.get_tables.return_value = ["CUSTOMER"]
        connector.get_views.return_value = []
        connector.get_materialized_views.return_value = []

        tool = DBFuncTool(connector)

        schemas = tool.list_schemas(catalog="SNOWFLAKE_SAMPLE_DATA")
        assert schemas.success == 1
        connector.get_schemas.assert_called_once_with("", "SNOWFLAKE_SAMPLE_DATA", include_sys=False)

        tables = tool.list_tables(catalog="SNOWFLAKE_SAMPLE_DATA", schema_name="TPCDS_SF10TCL")
        assert tables.success == 1
        connector.get_tables.assert_called_once_with("", "SNOWFLAKE_SAMPLE_DATA", "TPCDS_SF10TCL")

    def test_snowflake_catalog_argument_aliases_to_database_for_get_table_ddl(self):
        connector = Mock()
        connector.dialect = "snowflake"
        connector.catalog_name = ""
        connector.database_name = "SNOWFLAKE_SAMPLE_DATA"
        connector.schema_name = ""
        connector.get_tables_with_ddl.return_value = [
            {
                "identifier": "SNOWFLAKE_SAMPLE_DATA.TPCDS_SF10TCL.CUSTOMER",
                "definition": "CREATE TABLE CUSTOMER (...)",
            }
        ]

        tool = DBFuncTool(connector)
        result = tool.get_table_ddl(
            table_name="CUSTOMER",
            catalog="SNOWFLAKE_SAMPLE_DATA",
            schema_name="TPCDS_SF10TCL",
        )

        assert result.success == 1
        connector.get_tables_with_ddl.assert_called_once_with(
            catalog_name="",
            database_name="SNOWFLAKE_SAMPLE_DATA",
            schema_name="TPCDS_SF10TCL",
            tables=["CUSTOMER"],
        )

    def test_scoped_tables_loaded_from_agent_config(self, monkeypatch, mock_connector):
        """When scoped tables come from AgentConfig, describe_table should respect them."""

        class StubSchemaStore:
            def table_size(self):
                return 0

        class StubSchemaRAG:
            def __init__(self, *args, **kwargs):
                self.schema_store = StubSchemaStore()

        class StubSemanticRAG:
            def __init__(self, *args, **kwargs):
                pass

            def get_size(self):
                return 0

        monkeypatch.setattr("datus.tools.func_tool.database.SchemaWithValueRAG", StubSchemaRAG)
        monkeypatch.setattr("datus.tools.func_tool.database.SemanticDatasetRAG", StubSemanticRAG)

        class DummyModelConfig:
            model = "gpt-4o"

        class DummyAgentConfig:
            def __init__(self):
                self.agentic_nodes = {
                    "sales": {
                        "system_prompt": "Sales agent",
                        "scoped_context": {"tables": "db1.schema1.orders, db1.schema1.customers"},
                    }
                }

            def sub_agent_config(self, name: str):
                return self.agentic_nodes.get(name, {})

            def active_model(self):
                return DummyModelConfig()

        tool = DBFuncTool(mock_connector, agent_config=DummyAgentConfig(), sub_agent_name="sales")

        mock_connector.get_schema.reset_mock()
        allowed = tool.describe_table("orders")
        assert allowed.success == 1
        mock_connector.get_schema.assert_called_once()

        mock_connector.get_schema.reset_mock()
        denied = tool.describe_table("users")
        assert denied.success == 0
        mock_connector.get_schema.assert_not_called()


class TestScopedContextFromSubAgentConfig:
    """Test all DB operations when scoped_context is loaded from sub-agent config."""

    @pytest.fixture
    def scoped_tool(self, mock_connector, monkeypatch):
        """Create a DBFuncTool with scoped_context loaded via sub_agent_name."""

        class StubSchemaStore:
            def table_size(self):
                return 0

        class StubSchemaRAG:
            def __init__(self, *args, **kwargs):
                self.schema_store = StubSchemaStore()

        class StubSemanticRAG:
            def __init__(self, *args, **kwargs):
                pass

            def get_size(self):
                return 0

        monkeypatch.setattr("datus.tools.func_tool.database.SchemaWithValueRAG", StubSchemaRAG)
        monkeypatch.setattr("datus.tools.func_tool.database.SemanticDatasetRAG", StubSemanticRAG)

        class DummyModelConfig:
            model = "gpt-4o"

        class DummyAgentConfig:
            def __init__(self):
                self.agentic_nodes = {
                    "sales": {
                        "system_prompt": "Sales agent",
                        "scoped_context": {"tables": "db1.schema1.orders, db1.schema1.customers"},
                    }
                }

            def sub_agent_config(self, name: str):
                return self.agentic_nodes.get(name, {})

            def active_model(self):
                return DummyModelConfig()

        return DBFuncTool(mock_connector, agent_config=DummyAgentConfig(), sub_agent_name="sales")

    def test_list_databases(self, scoped_tool, mock_connector):
        """list_databases should only return databases referenced in scoped tables."""
        result = scoped_tool.list_databases()
        assert result.success == 1
        assert result.result == ["db1"]

    def test_list_schemas(self, scoped_tool, mock_connector):
        """list_schemas should only return schemas referenced in scoped tables."""
        result = scoped_tool.list_schemas(database="db1")
        assert result.success == 1
        assert result.result == ["schema1"]

    def test_list_schemas_blocked_database(self, scoped_tool, mock_connector):
        """list_schemas for an out-of-scope database should return empty."""
        result = scoped_tool.list_schemas(database="db2")
        assert result.success == 1
        assert result.result == []

    def test_list_tables(self, scoped_tool, mock_connector):
        """list_tables should only return in-scope tables."""
        result = scoped_tool.list_tables(database="db1", schema_name="schema1")
        assert result.success == 1
        names = [entry["qualified_name"] for entry in result.result]
        assert "orders" in names
        assert "users" not in names

    def test_describe_table_allowed(self, scoped_tool, mock_connector):
        """describe_table should succeed for in-scope tables."""
        result = scoped_tool.describe_table("orders")
        assert result.success == 1
        mock_connector.get_schema.assert_called_once()

    def test_describe_table_blocked(self, scoped_tool, mock_connector):
        """describe_table should fail for out-of-scope tables."""
        result = scoped_tool.describe_table("users")
        assert result.success == 0
        assert "outside the scoped context" in result.error
        mock_connector.get_schema.assert_not_called()

    def test_get_table_ddl_allowed(self, scoped_tool, mock_connector):
        """get_table_ddl should succeed for in-scope tables."""
        mock_connector.get_tables_with_ddl.return_value = [
            {"identifier": "db1.schema1.orders", "definition": "CREATE TABLE orders (...)"},
        ]
        result = scoped_tool.get_table_ddl("orders")
        assert result.success == 1

    def test_get_table_ddl_blocked(self, scoped_tool, mock_connector):
        """get_table_ddl should fail for out-of-scope tables."""
        result = scoped_tool.get_table_ddl("users")
        assert result.success == 0
        assert "outside the scoped context" in result.error
        mock_connector.get_tables_with_ddl.assert_not_called()

    def test_read_query_allowed(self, scoped_tool, mock_connector):
        """read_query should succeed when SQL only references in-scope tables."""
        result = scoped_tool.read_query("SELECT * FROM db1.schema1.orders")
        assert result.success == 1
        mock_connector.execute_query.assert_called_once()

    def test_read_query_blocked(self, scoped_tool, mock_connector):
        """read_query should fail when SQL references out-of-scope tables."""
        result = scoped_tool.read_query("SELECT * FROM db1.schema1.users")
        assert result.success == 0
        assert "outside scoped context" in result.error
        mock_connector.execute_query.assert_not_called()

    def test_read_query_join_mixed_scope(self, scoped_tool, mock_connector):
        """read_query should fail when JOIN mixes in-scope and out-of-scope tables."""
        result = scoped_tool.read_query(
            "SELECT o.id FROM db1.schema1.orders o JOIN db1.schema1.users u ON o.uid = u.id"
        )
        assert result.success == 0
        assert "outside scoped context" in result.error
        mock_connector.execute_query.assert_not_called()

    def test_read_query_join_all_in_scope(self, scoped_tool, mock_connector):
        """read_query should succeed when all JOINed tables are in scope."""
        result = scoped_tool.read_query(
            "SELECT o.id FROM db1.schema1.orders o JOIN db1.schema1.customers c ON o.cid = c.id"
        )
        assert result.success == 1
        mock_connector.execute_query.assert_called_once()

    def test_read_query_subquery_out_of_scope(self, scoped_tool, mock_connector):
        """read_query should fail when a subquery references out-of-scope tables."""
        result = scoped_tool.read_query(
            "SELECT * FROM db1.schema1.orders WHERE uid IN (SELECT id FROM db1.schema2.secrets)"
        )
        assert result.success == 0
        assert "outside scoped context" in result.error
        mock_connector.execute_query.assert_not_called()

    def test_read_query_sub_agent_scope_rejects_show_tables(self, scoped_tool, mock_connector):
        result = scoped_tool.read_query("SHOW TABLES")
        assert result.success == 0
        assert "list_tables" in result.error
        mock_connector.execute_query.assert_not_called()


class TestCheckSqlTableScopeDialects:
    """_check_sql_table_scope must handle partial (non-fully-qualified) table names across dialects."""

    @staticmethod
    def _make_tool(monkeypatch, dialect, capabilities, scoped_tables, **kw):
        from datus_db_core import connector_registry

        monkeypatch.setitem(connector_registry._capabilities, connector_registry._resolve_key(dialect), capabilities)
        connector = Mock()
        connector.dialect = dialect
        connector.catalog_name = kw.get("catalog_name", "")
        connector.database_name = kw.get("database_name", "")
        connector.schema_name = kw.get("schema_name", "")
        return DBFuncTool(connector, scoped_tables=scoped_tables)

    @pytest.mark.parametrize(
        "dialect, capabilities",
        [
            ("starrocks", {"catalog", "database"}),
            ("mysql", {"database"}),
            ("trino", {"catalog", "schema"}),
            ("clickhouse", {"database"}),
            ("hive", {"database"}),
        ],
    )
    def test_structure_reads_check_the_named_object(self, monkeypatch, dialect, capabilities):
        tool = self._make_tool(monkeypatch, dialect, capabilities, {"sales.*"})
        assert tool._check_sql_table_scope("SHOW CREATE TABLE sales.orders") == []
        assert tool._check_sql_table_scope("SHOW CREATE TABLE hr.salary") == ["hr.salary"]
        assert tool._check_sql_table_scope("DESCRIBE TABLE sales.orders") == []
        assert tool._check_sql_table_scope("DESC hr.salary") == ["hr.salary"]

    @pytest.mark.parametrize(
        "dialect, prefix",
        [
            ("mysql", "SHOW CREATE VIEW"),
            ("starrocks", "SHOW CREATE MATERIALIZED VIEW"),
            ("mysql", "SHOW INDEX FROM"),
            ("mysql", "SHOW INDEXES IN"),
            ("mysql", "SHOW KEYS FROM"),
            ("hive", "SHOW PARTITIONS"),
            ("starrocks", "SHOW PARTITIONS FROM"),
            ("hive", "SHOW TBLPROPERTIES"),
            ("hive", "DESCRIBE EXTENDED"),
            ("hive", "DESC FORMATTED"),
            ("hive", "DESCRIBE TABLE FORMATTED"),
            ("hive", "DESC EXTENDED TABLE"),
        ],
    )
    def test_metadata_scope_checks_each_object_before_execution(self, monkeypatch, dialect, prefix):
        capabilities = {"catalog", "database"} if dialect == "starrocks" else {"database"}
        tool = self._make_tool(monkeypatch, dialect, capabilities, {"sales.*"})
        assert tool._check_sql_table_scope(f"{prefix} sales.orders") == []
        assert tool._check_sql_table_scope(f"{prefix} hr.`sales.orders`") == ["hr.sales.orders"]

    @pytest.mark.parametrize(
        "dialect, prefix",
        [
            ("mysql", "SHOW COLUMNS IN"),
            ("mysql", "SHOW FULL COLUMNS IN"),
            ("snowflake", "SHOW COLUMNS IN TABLE"),
            ("snowflake", "SHOW FULL COLUMNS IN TABLE"),
        ],
    )
    def test_show_columns_in_checks_the_named_table(self, monkeypatch, dialect, prefix):
        capabilities = {"database", "schema"} if dialect == "snowflake" else {"database"}
        tool = self._make_tool(monkeypatch, dialect, capabilities, {"sales.*"})
        assert tool._check_sql_table_scope(f"{prefix} sales.orders") == []
        assert tool._check_sql_table_scope(f"{prefix} hr.salary") == ["hr.salary"]

    def test_describe_query_respects_table_scope(self, monkeypatch):
        tool = self._make_tool(monkeypatch, "duckdb", {"database", "schema"}, {"sales.*"})
        assert tool._check_sql_table_scope("DESCRIBE SELECT 1") == []
        assert tool._check_sql_table_scope("DESCRIBE SELECT * FROM sales.orders") == []
        assert tool._check_sql_table_scope("DESCRIBE SELECT * FROM hr.salary") == ["hr.salary"]
        sql = "DESCRIBE WITH cte AS (SELECT * FROM hr.salary) SELECT * FROM cte"
        assert tool._check_sql_table_scope(sql) == ["hr.salary"]

    def test_information_schema_uses_the_physical_view_scope(self, monkeypatch):
        sql = "SELECT column_name FROM information_schema.columns"
        tool = self._make_tool(monkeypatch, "mysql", {"database"}, {"sales.*"})
        assert tool._check_sql_table_scope(sql) == ["information_schema.columns"]
        for scope in ({"information_schema.columns"}, set()):
            tool = self._make_tool(monkeypatch, "mysql", {"database"}, scope)
            assert tool._check_sql_table_scope(sql) == []

    @pytest.mark.parametrize("sql", ["SHOW CREATE TABLE orders", "SELECT * FROM orders", "DESC orders"])
    def test_sql_requires_a_constrained_database(self, monkeypatch, sql):
        tool = self._make_tool(monkeypatch, "mysql", {"database"}, {"sales.orders"})
        with pytest.raises(ValueError, match="Unresolved database.*qualify.*configure context"):
            tool._check_sql_table_scope(sql)
        tool._primary_connector.database_name = "sales"
        assert tool._check_sql_table_scope(sql) == []

    def test_unqualified_sql_needs_a_resolved_schema_unless_a_matching_pattern_allows_any(self, monkeypatch):
        tool = self._make_tool(monkeypatch, "postgresql", {"database", "schema"}, {"sales.orders", "items"})
        with pytest.raises(ValueError, match="Unresolved schema"):
            tool._check_sql_table_scope("SELECT * FROM orders")
        assert tool._check_sql_table_scope("SELECT * FROM items") == []

    def test_quoted_dots_cannot_move_a_table_into_another_database(self, monkeypatch):
        tool = self._make_tool(monkeypatch, "mysql", {"database"}, {"sales.*"})
        assert tool._check_sql_table_scope("SHOW CREATE TABLE `sales`.`a.b`") == []
        assert tool._check_sql_table_scope("SHOW CREATE TABLE `hr`.`sales.orders`") == ["hr.sales.orders"]

    def test_structure_reads_preserve_catalog_and_quoted_dots(self, monkeypatch):
        tool = self._make_tool(monkeypatch, "starrocks", {"catalog", "database"}, {"cat.sales.*"})
        assert tool._check_sql_table_scope("SHOW CREATE TABLE cat.sales.orders") == []
        assert tool._check_sql_table_scope("SHOW CREATE TABLE cat.`sales`.`a.b`") == []
        assert tool._check_sql_table_scope("SHOW CREATE TABLE cat.hr.`sales.orders`") == ["cat.hr.sales.orders"]
        assert tool._check_sql_table_scope("SHOW CREATE TABLE other.sales.orders") == ["other.sales.orders"]

    def test_sqlite_pragma_checks_the_attached_database_and_literal_table(self, monkeypatch):
        tool = self._make_tool(monkeypatch, "sqlite", {"database"}, {'aux."a.b"'}, database_name="main")
        assert tool._check_sql_table_scope("PRAGMA aux.table_info('a.b')") == []
        assert tool._check_sql_table_scope('PRAGMA aux.table_xinfo("a.b")') == []
        assert tool._check_sql_table_scope("PRAGMA table_info('a.b')") == ["a.b"]
        assert tool._check_sql_table_scope("PRAGMA aux.table_info(b)") == ["aux.b"]

    def test_mysql(self, monkeypatch):
        """MySQL: [database, table]."""
        tool = self._make_tool(
            monkeypatch,
            "mysql",
            {"database"},
            scoped_tables={"mydb.orders", "mydb.users"},
            database_name="mydb",
        )
        assert tool._check_sql_table_scope("SELECT * FROM orders") == []
        assert tool._check_sql_table_scope("SELECT * FROM mydb.orders") == []
        assert tool._check_sql_table_scope("SELECT * FROM mydb.secret") != []

    def test_starrocks(self, monkeypatch):
        """StarRocks: [catalog, database, table]."""
        tool = self._make_tool(
            monkeypatch,
            "starrocks",
            {"catalog", "database"},
            scoped_tables={"ctl1.db1.tb1", "ctl1.db1.tb2"},
            catalog_name="ctl1",
            database_name="db1",
        )
        assert tool._check_sql_table_scope("SELECT * FROM tb1") == []
        assert tool._check_sql_table_scope("SELECT * FROM db1.tb1") == []
        assert tool._check_sql_table_scope("SELECT * FROM ctl1.db1.tb1") == []
        assert tool._check_sql_table_scope("SELECT * FROM db1.tb3") != []

    def test_starrocks_empty_catalog(self, monkeypatch):
        """StarRocks: empty catalog_name + a constrained catalog must be resolved."""
        tool = self._make_tool(
            monkeypatch,
            "starrocks",
            {"catalog", "database"},
            scoped_tables={"ctl1.db1.tb1"},
            catalog_name="",
            database_name="db1",
        )
        with pytest.raises(ValueError, match="Unresolved catalog"):
            tool._check_sql_table_scope("SELECT * FROM db1.tb1")
        with pytest.raises(ValueError, match="Unresolved catalog"):
            tool._check_sql_table_scope("SELECT * FROM tb1")
        assert tool._check_sql_table_scope("SELECT * FROM ctl1.db1.tb1") == []

    def test_postgresql(self, monkeypatch):
        """PostgreSQL: [database, schema, table]."""
        tool = self._make_tool(
            monkeypatch,
            "postgresql",
            {"database", "schema"},
            scoped_tables={"mydb.public.orders"},
            database_name="mydb",
            schema_name="public",
        )
        assert tool._check_sql_table_scope("SELECT * FROM orders") == []
        assert tool._check_sql_table_scope("SELECT * FROM public.orders") == []
        assert tool._check_sql_table_scope("SELECT * FROM mydb.public.orders") == []
        assert tool._check_sql_table_scope("SELECT * FROM public.secret") != []

    def test_hive(self, monkeypatch):
        """Hive: [database, table]."""
        tool = self._make_tool(
            monkeypatch,
            "hive",
            {"database"},
            scoped_tables={"default.logs"},
            database_name="default",
        )
        assert tool._check_sql_table_scope("SELECT * FROM logs") == []
        assert tool._check_sql_table_scope("SELECT * FROM `default`.logs") == []
        assert tool._check_sql_table_scope("SELECT * FROM `default`.secret") != []

    def test_snowflake(self, monkeypatch):
        """Snowflake: [database, schema, table]."""
        tool = self._make_tool(
            monkeypatch,
            "snowflake",
            {"database", "schema"},
            scoped_tables={"analytics.public.orders"},
            database_name="analytics",
            schema_name="public",
        )
        assert tool._check_sql_table_scope("SELECT * FROM orders") == []
        assert tool._check_sql_table_scope("SELECT * FROM public.orders") == []
        assert tool._check_sql_table_scope("SELECT * FROM analytics.public.orders") == []
        assert tool._check_sql_table_scope("SELECT * FROM public.secret") != []

    def test_snowflake_empty_catalog(self, monkeypatch):
        """Snowflake: empty catalog_name + partial SQL should still match."""
        tool = self._make_tool(
            monkeypatch,
            "snowflake",
            {"database", "schema"},
            scoped_tables={"analytics.public.orders"},
            catalog_name="",
            database_name="analytics",
            schema_name="public",
        )
        assert tool._check_sql_table_scope("SELECT * FROM orders") == []
        assert tool._check_sql_table_scope("SELECT * FROM public.orders") == []

    def test_clickhouse(self, monkeypatch):
        """ClickHouse: [database, table]."""
        tool = self._make_tool(
            monkeypatch,
            "clickhouse",
            {"database"},
            scoped_tables={"default.hits"},
            database_name="default",
        )
        assert tool._check_sql_table_scope("SELECT * FROM hits") == []
        assert tool._check_sql_table_scope("SELECT * FROM default.hits") == []
        assert tool._check_sql_table_scope("SELECT * FROM default.secret") != []

    def test_spark(self, monkeypatch):
        """Spark: [catalog, database, table]."""
        tool = self._make_tool(
            monkeypatch,
            "spark",
            {"catalog", "database"},
            scoped_tables={"spark_catalog.default.events"},
            catalog_name="spark_catalog",
            database_name="default",
        )
        assert tool._check_sql_table_scope("SELECT * FROM events") == []
        assert tool._check_sql_table_scope("SELECT * FROM `default`.events") == []
        assert tool._check_sql_table_scope("SELECT * FROM spark_catalog.`default`.events") == []
        assert tool._check_sql_table_scope("SELECT * FROM `default`.secret") != []

    def test_spark_empty_catalog(self, monkeypatch):
        """Spark: empty catalog_name + a constrained catalog must be resolved."""
        tool = self._make_tool(
            monkeypatch,
            "spark",
            {"catalog", "database"},
            scoped_tables={"spark_catalog.default.events"},
            catalog_name="",
            database_name="default",
        )
        with pytest.raises(ValueError, match="Unresolved catalog"):
            tool._check_sql_table_scope("SELECT * FROM events")
        with pytest.raises(ValueError, match="Unresolved catalog"):
            tool._check_sql_table_scope("SELECT * FROM `default`.events")
        assert tool._check_sql_table_scope("SELECT * FROM spark_catalog.`default`.events") == []


class TestDBFuncToolEdgeCases:
    """Test edge cases for DBFuncTool."""

    def test_empty_results(self, db_func_tool, mock_connector):
        """Test methods with empty results."""
        # Setup empty returns
        mock_connector.get_catalogs.return_value = []
        mock_connector.get_databases.return_value = []
        mock_connector.get_schemas.return_value = []
        mock_connector.get_tables.return_value = []

        # Test each method
        methods = [
            db_func_tool.list_databases,
            db_func_tool.list_schemas,
            lambda: db_func_tool.list_tables(include_views=False),
        ]

        for method in methods:
            result = method()
            assert result.success == 1
            assert result.result == []

    def test_different_dialects(self):
        """Test available_tools with different database dialects."""
        dialects = [
            "postgres",
            "mysql",
            "starrocks",
            DBType.DUCKDB,
            DBType.SQLITE,
            "snowflake",
        ]

        for dialect in dialects:
            mock_connector = Mock()
            mock_connector.dialect = dialect

            tool = DBFuncTool(mock_connector)
            tools = tool.available_tools()

            expected_tool_count = 4  # list_tables, describe_table, execute_sql, export_query
            if connector_registry.support_database(dialect):
                expected_tool_count += 1
            if connector_registry.support_schema(dialect):
                expected_tool_count += 1
            # import_database_file / check_datasource_quality speak DuckDB directly
            # (ATTACH, duckdb_tables(), CHECKPOINT), and plan_datasource plans the database they
            # act on, so the three mount together and only for that dialect.
            if str(getattr(dialect, "value", dialect)).lower() == "duckdb":
                expected_tool_count += 3  # plan_datasource, import_database_file, check_datasource_quality

            assert len(tools) == expected_tool_count, f"Failed for dialect {dialect}"

    def test_error_handling_different_exceptions(self, db_func_tool, mock_connector):
        """Test that different exception types are handled properly."""
        test_cases = [
            (ValueError("Invalid parameter"), "Invalid parameter"),
            (RuntimeError("Connection failed"), "Connection failed"),
            (Exception("Generic error"), "Generic error"),
        ]

        for exception, expected_error in test_cases:
            mock_connector.get_tables.side_effect = exception

            result = db_func_tool.list_tables()

            assert result.success == 0
            assert expected_error in result.error

    def test_method_return_types(self, db_func_tool):
        """Test that all methods return FuncToolResult instances."""
        methods_to_test = [
            db_func_tool.list_databases,
            db_func_tool.list_schemas,
            lambda: db_func_tool.list_tables(),
            lambda: db_func_tool.describe_table("test"),
            lambda: db_func_tool.read_query("SELECT 1"),
        ]

        for method in methods_to_test:
            result = method()
            assert isinstance(result, FuncToolResult)


class TestDBFuncToolIntegration:
    """Integration-style tests for DBFuncTool."""

    def _build_metadata_batch(self):
        return FakeRecordBatch(
            [
                {
                    "catalog_name": "",
                    "database_name": "db1",
                    "schema_name": "public",
                    "table_name": "orders",
                    "table_type": "table",
                    "definition": "CREATE TABLE orders (...);",
                    "identifier": "db1.public.orders",
                    "_distance": 0.05,
                }
            ]
        )

    def _build_sample_batch(self):
        return FakeRecordBatch(
            [
                {
                    "identifier": "db1.public.orders",
                    "catalog_name": "",
                    "database_name": "db1",
                    "schema_name": "public",
                    "table_name": "orders",
                    "table_type": "table",
                    "sample_rows": [{"id": 1, "total": 10}],
                    "_distance": 0.07,
                }
            ]
        )

    def _build_csv_sample_batch(self):
        return FakeRecordBatch(
            [
                {
                    "identifier": "db1.public.orders",
                    "catalog_name": "",
                    "database_name": "db1",
                    "schema_name": "public",
                    "table_name": "orders",
                    "table_type": "table",
                    "sample_rows": "id,total\n1,10\n",
                }
            ]
        )

    def _build_metadata_doc_batch(self):
        return FakeRecordBatch(
            [
                {
                    "catalog_name": "",
                    "database_name": "db1",
                    "schema_name": "public",
                    "table_name": "orders",
                    "table_type": "table",
                    "identifier": "db1.public.orders",
                    "title": "db1.public.orders",
                    "payload_json": json.dumps(
                        {
                            "identifier": "db1.public.orders",
                            "catalog_name": "",
                            "database_name": "db1",
                            "schema_name": "public",
                            "table_name": "orders",
                            "table_type": "table",
                        }
                    ),
                    "_score": 3.5,
                }
            ]
        )

    def test_search_table_returns_metadata_and_samples(self, db_func_tool):
        """search_table should emit metadata and sample rows when available."""
        db_func_tool.has_schema = True
        db_func_tool.schema_rag = Mock()
        db_func_tool.schema_rag.search_similar.return_value = (
            self._build_metadata_batch(),
            self._build_sample_batch(),
        )

        result = db_func_tool.search_table("orders table")

        assert result.success == 1
        metadata = result.result["metadata"]
        assert "sample_data" not in result.result
        assert metadata[0] == {
            "table_name": "db1.public.orders",
            "sample_rows": [{"id": 1, "total": 10}],
        }
        assert "_distance" not in metadata[0]

    @pytest.mark.parametrize(
        "excluded_schema, excluded_table", [("private", "users"), ("public", "[orders]"), ("public", " orders")]
    )
    def test_search_table_with_additional_scope_only_returns_permitted_samples(
        self, mock_connector, excluded_schema, excluded_table
    ):
        tool = DBFuncTool(mock_connector, additional_scoped_tables=["db1.public.orders"])
        tool.has_schema = True
        tool.schema_rag = Mock()
        metadata = self._build_metadata_batch().to_pylist()
        excluded = {
            **metadata[0],
            "table_name": excluded_table,
            "schema_name": excluded_schema,
            "identifier": f"db1.{excluded_schema}.{excluded_table}",
        }
        metadata.append(excluded)
        samples = self._build_sample_batch().to_pylist()
        samples.append({**excluded, "sample_rows": [{"id": 2}]})
        tool.schema_rag.search_similar.return_value = FakeRecordBatch(metadata), FakeRecordBatch(samples)

        result = tool.search_table("tables")

        assert result.success == 1
        assert result.result["metadata"] == [
            {"table_name": "db1.public.orders", "sample_rows": [{"id": 1, "total": 10}]}
        ]

    @pytest.mark.parametrize("include_permitted_sample", [True, False])
    def test_search_table_scope_preserves_literal_dots_in_table_names(self, mock_connector, include_permitted_sample):
        mock_connector.schema_name = ""
        tool = DBFuncTool(mock_connector, additional_scoped_tables=["db1.public.*"])
        tool.has_schema = True
        tool.schema_rag = Mock()
        identifier = "db1.public.orders.period"
        permitted = {
            "database_name": "db1",
            "schema_name": "public",
            "table_name": "orders.period",
            "identifier": identifier,
        }
        excluded = {
            "database_name": "db1",
            "schema_name": "public.orders",
            "table_name": "period",
            "identifier": identifier,
        }
        samples = [{**permitted, "sample_rows": [{"id": 1}]}] if include_permitted_sample else []
        samples.append({**excluded, "sample_rows": [{"id": 2}]})
        tool.schema_rag.search_similar.return_value = (
            FakeRecordBatch([permitted, excluded]),
            FakeRecordBatch(samples),
        )

        result = tool.search_table("orders")

        assert result.success == 1
        expected = {"table_name": identifier}
        if include_permitted_sample:
            expected["sample_rows"] = [{"id": 1}]
        assert result.result["metadata"] == [expected]

    def test_search_table_enriches_semantic_model(self, db_func_tool):
        """When semantic models exist, metadata rows should include enriched context."""
        db_func_tool.has_schema = True
        db_func_tool.schema_rag = Mock()
        db_func_tool.schema_rag.search_similar.return_value = (self._build_metadata_batch(), self._build_sample_batch())
        db_func_tool.has_semantic_datasets = True
        db_func_tool._semantic_datasets = Mock()
        db_func_tool._semantic_datasets.list_datasets.return_value = [
            {"semantic_model_name": "orders_model", "dataset_name": "orders", "description": "Orders summary"}
        ]

        result = db_func_tool.search_table("orders table")

        assert result.success == 1
        metadata = result.result["metadata"]
        assert metadata[0]["table_name"] == "db1.public.orders"
        assert metadata[0]["description"] == "Orders summary"
        assert metadata[0]["sample_rows"] == [{"id": 1, "total": 10}]
        assert "semantic_model_name" not in metadata[0]
        assert "dataset_name" not in metadata[0]
        assert "sample_data" not in result.result
        db_func_tool._semantic_datasets.list_datasets.assert_called_once()

    def test_search_table_uses_metadata_fts_rag_entrypoint(self, db_func_tool):
        """FTS metadata configs should query the metadata search_table API directly."""
        db_func_tool.agent_config = SimpleNamespace(
            kb_search=SimpleNamespace(mode="fts"),
            kb_search_mode="fts",
        )
        db_func_tool.has_schema = True
        db_func_tool.schema_rag = Mock()
        db_func_tool.schema_rag.search_table.return_value = self._build_metadata_doc_batch()
        db_func_tool.schema_rag.sample_rows_for_search_results.return_value = self._build_sample_batch()
        db_func_tool.schema_rag.last_search_info = {
            "configured_mode": "fts",
            "index_status": "ready",
            "index_version": 1,
        }
        db_func_tool.schema_rag.search_similar.side_effect = AssertionError("legacy search should not be called")

        result = db_func_tool.search_table("orders table")

        assert result.success == 1
        metadata = result.result["metadata"]
        assert metadata[0]["table_name"] == "db1.public.orders"
        assert "_score" not in metadata[0]
        assert "_relevance_score" not in metadata[0]
        assert "_distance" not in metadata[0]
        assert metadata[0]["sample_rows"] == [{"id": 1, "total": 10}]
        assert "sample_data" not in result.result
        assert "retrieval" not in result.result
        db_func_tool.schema_rag.search_table.assert_called_once_with(
            "orders table",
            catalog_name="",
            database_name="db1",
            schema_name="",
            table_type="full",
            top_n=5,
        )
        db_func_tool.schema_rag.sample_rows_for_search_results.assert_called_once()
        db_func_tool.schema_rag.search_similar.assert_not_called()

    def test_search_table_parses_csv_sample_rows_inline(self, db_func_tool):
        """Stored CSV sample rows should be returned inline on the matching metadata item."""
        db_func_tool.has_schema = True
        db_func_tool.schema_rag = Mock()
        db_func_tool.schema_rag.search_similar.return_value = (
            self._build_metadata_batch(),
            self._build_csv_sample_batch(),
        )

        result = db_func_tool.search_table("orders table")

        assert result.success == 1
        assert result.result["metadata"][0]["sample_rows"] == [{"id": "1", "total": "10"}]

    @pytest.mark.parametrize("tool_name", ["list_tables", "list_databases", "list_schemas", "describe_table"])
    def test_tool_transformation_integration(self, db_func_tool, tool_name):
        """Check the model-visible schema and discovery guidance for each tool."""
        scoped_guidance = ("within scope", "Prefer this over", "system-catalog queries")
        pagination_guidance = (
            '"items"',
            '"total": int',
            '"has_more": bool',
            '"extra"',
            '"snapshot_id": str',
            '"offset": int',
            '"returned": int',
            '"next_offset": int | None',
            "`next_offset` is `null` on the last page",
            "default to `page_size=200` with no hard upper limit",
            "Python and MCP calls without pagination arguments return the complete list",
            "When `has_more` is true",
            "pass `result.extra.snapshot_id` as `snapshot_id`",
            "`result.extra.next_offset` as `offset`",
            "Keep filters unchanged",
            "Omitted filters inherit their values from the snapshot",
            "`page_size` can change",
            "To change any filter, start a new query with `offset=0` and `snapshot_id=null`",
        )
        guidance = {
            "list_tables": (
                *scoped_guidance,
                *pagination_guidance,
                "tables, views, and materialized views",
                "SHOW TABLES",
                '{"type": "table|view|materialized_view", "qualified_name": str}',
                "[db.][schema.]table",
            ),
            "list_databases": (*pagination_guidance, "databases accessible", '{"name": str}'),
            "list_schemas": (*pagination_guidance, "schema names", '{"name": str}'),
            "describe_table": (
                *scoped_guidance,
                "all columns",
                "semantic model metadata",
                "without SQL preview compression",
                "DESCRIBE",
            ),
        }
        pagination_params = {
            "page_size": ("positive", "Agent default is 200", "no hard upper limit"),
            "offset": ("0 for a new query", "result.extra.next_offset"),
            "snapshot_id": ("result.extra.snapshot_id", "null for a new query"),
        }
        expected_params = {
            "list_tables": pagination_params,
            "list_databases": pagination_params,
            "list_schemas": pagination_params,
            "describe_table": {},
        }
        tool = db_func_tool.to_function_tool(getattr(db_func_tool, tool_name))

        assert tool.name == tool_name
        description = " ".join(tool.description.split())
        for fragment in guidance[tool_name]:
            assert fragment in description
        assert hasattr(tool, "params_json_schema")

        # Verify the schema is a dict and doesn't contain 'self'.
        schema = tool.params_json_schema
        assert isinstance(schema, dict), f"Expected dict schema, got {type(schema).__name__}"
        assert "self" not in schema.get("properties", {})
        assert "self" not in schema.get("required", [])
        assert "catalog" not in schema.get("properties", {})

        for param, fragments in expected_params[tool_name].items():
            param_description = schema["properties"][param]["description"]
            for fragment in fragments:
                assert fragment in param_description

    def test_compression_integration(self, db_func_tool, mock_connector):
        """Test that read_query properly uses compression."""

        # Mock query result data
        test_data = [{"id": 1, "name": "test"}, {"id": 2, "name": "test2"}]
        mock_query_result = Mock()
        mock_query_result.success = True
        mock_query_result.sql_return = test_data
        mock_connector.execute_query.return_value = mock_query_result

        result = db_func_tool.read_query("SELECT * FROM users")

        assert result.success == 1
        assert result.result["original_rows"] == 2
        assert result.result["original_columns"] == ["id", "name"]
        assert result.result["is_compressed"] is False


class TestDBFuncToolMultiConnector:
    """Test cases for DBFuncTool multi-connector mode."""

    @pytest.fixture(autouse=True)
    def mock_storage_classes(self, monkeypatch):
        """Mock storage classes to avoid actual storage initialization."""

        class StubSchemaStore:
            def table_size(self):
                return 0

        class StubSchemaRAG:
            def __init__(self, *args, **kwargs):
                self.schema_store = StubSchemaStore()

        class StubSemanticRAG:
            def __init__(self, *args, **kwargs):
                pass

            def get_size(self):
                return 0

        monkeypatch.setattr("datus.tools.func_tool.database.SchemaWithValueRAG", StubSchemaRAG)
        monkeypatch.setattr("datus.tools.func_tool.database.SemanticDatasetRAG", StubSemanticRAG)

    @pytest.fixture
    def mock_agent_config(self):
        """Create a mock AgentConfig for multi-connector tests."""
        config = Mock()
        config.current_datasource = "db1"
        # Return multiple databases to trigger multi-connector mode
        config.current_db_configs.return_value = {"db1": {}, "db2": {}}
        config.active_plugin_names.return_value = set()
        config.policy_context = {}
        return config

    @pytest.fixture
    def mock_single_db_agent_config(self):
        """Create a mock AgentConfig with single database."""
        config = Mock()
        config.current_datasource = "db1"
        # Return single database to trigger single connector mode
        config.current_db_configs.return_value = {"db1": {}}
        config.active_plugin_names.return_value = set()
        config.policy_context = {}
        return config

    def test_single_connector_mode_backward_compatibility(self):
        """Test that single connector mode still works (backward compatibility)."""
        connector = Mock()
        connector.dialect = "sqlite"
        connector.database_name = "test_db"
        connector.catalog_name = ""
        connector.schema_name = ""

        tool = DBFuncTool(connector)

        # Verify single connector mode
        assert tool._db_manager is None
        assert tool._primary_connector is connector
        assert tool.connector is connector
        assert tool._get_connector() is connector
        assert tool._get_connector("any_db") is connector  # Always returns same connector

    def test_multi_connector_mode_initialization(self, mock_agent_config):
        """Test that DBFuncTool can be initialized with DBManager."""
        from datus.tools.db_tools.db_manager import DBManager

        # Create a mock DBManager
        mock_db_manager = Mock(spec=DBManager)
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.database_name = "db1"
        mock_connector.catalog_name = ""
        mock_connector.schema_name = ""
        mock_db_manager.get_conn.return_value = mock_connector

        tool = DBFuncTool(
            mock_db_manager,
            agent_config=mock_agent_config,
            default_datasource="db1",
            connector_cache_size=4,
        )

        # Verify multi-connector mode
        assert tool._db_manager is mock_db_manager
        assert tool._default_datasource == "db1"
        assert tool._connector_cache_size == 4
        assert tool._primary_connector is mock_connector
        # Primary connector bound to (default datasource, default database="").
        mock_db_manager.get_conn.assert_called_once_with("db1", "")

    def test_multi_connector_requires_agent_config(self):
        """Test that multi-connector mode requires agent_config parameter."""
        from datus.tools.db_tools.db_manager import DBManager

        mock_db_manager = Mock(spec=DBManager)

        with pytest.raises(ValueError, match="agent_config is required"):
            DBFuncTool(mock_db_manager)

    def test_single_db_config_uses_multi_connector_mode(self, mock_single_db_agent_config):
        """Test that single db config with DBManager still uses multi-connector mode."""
        from datus.tools.db_tools.db_manager import DBManager

        mock_db_manager = Mock(spec=DBManager)
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.database_name = "db1"
        mock_connector.catalog_name = ""
        mock_connector.schema_name = ""
        mock_db_manager.get_conn.return_value = mock_connector

        tool = DBFuncTool(
            mock_db_manager,
            agent_config=mock_single_db_agent_config,
        )

        assert tool._db_manager is mock_db_manager
        assert tool._primary_connector is mock_connector
        assert tool._is_multi_connector

    def test_mixed_dialect_tool_schema_keeps_catalog(self):
        """Keep catalog visible when any configured datasource supports it."""
        from datus.tools.db_tools.db_manager import DBManager

        connector_registry.register_handlers("starrocks", capabilities={"catalog", "database"})
        connector_registry.register_handlers("snowflake", capabilities={"database", "schema"})

        mock_db_manager = Mock(spec=DBManager)
        mock_connector = Mock()
        mock_connector.dialect = "snowflake"
        mock_connector.database_name = "SNOWFLAKE_SAMPLE_DATA"
        mock_connector.catalog_name = ""
        mock_connector.schema_name = "TPCDS_SF10TCL"
        mock_db_manager.get_conn.return_value = mock_connector

        mock_config = Mock()
        mock_config.active_model.return_value.model = "gpt-5.4"
        mock_config.current_datasource = "my_snowflake"
        mock_config.current_db_configs.return_value = {
            "my_snowflake": SimpleNamespace(type="snowflake"),
            "my_starrocks": SimpleNamespace(type="starrocks"),
        }

        tool = DBFuncTool(
            mock_db_manager,
            agent_config=mock_config,
            default_datasource="my_snowflake",
        )

        schema = tool.to_function_tool(tool.list_tables).params_json_schema
        assert "catalog" in schema.get("properties", {})

    def test_mixed_dialect_available_tools_use_all_configured_dialects(self):
        """Publish discovery tools when any configured datasource supports them."""
        from datus.tools.db_tools.db_manager import DBManager

        connector_registry.register_handlers("sqlite", capabilities=set())
        connector_registry.register_handlers("snowflake", capabilities={"database", "schema"})

        mock_db_manager = Mock(spec=DBManager)
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.database_name = "local"
        mock_connector.catalog_name = ""
        mock_connector.schema_name = ""
        mock_db_manager.get_conn.return_value = mock_connector

        mock_config = Mock()
        mock_config.active_model.return_value.model = "gpt-5.4"
        mock_config.current_datasource = "local"
        mock_config.current_db_configs.return_value = {
            "local": SimpleNamespace(type="sqlite"),
            "warehouse": SimpleNamespace(type="snowflake"),
        }

        tool = DBFuncTool(
            mock_db_manager,
            agent_config=mock_config,
            default_datasource="local",
        )

        tool_names = {available_tool.name for available_tool in tool.available_tools()}
        assert "list_databases" in tool_names
        assert "list_schemas" in tool_names

    def test_get_connector_cache_hit(self, mock_agent_config):
        """Test that _get_connector uses cache for repeated calls."""
        from datus.tools.db_tools.db_manager import DBManager

        mock_db_manager = Mock(spec=DBManager)
        mock_connector1 = Mock()
        mock_connector1.dialect = "sqlite"
        mock_connector1.database_name = "db1"
        mock_connector1.catalog_name = ""
        mock_connector1.schema_name = ""

        mock_connector2 = Mock()
        mock_connector2.dialect = "sqlite"
        mock_connector2.database_name = "db2"

        mock_db_manager.first_conn.return_value = mock_connector1
        mock_db_manager.get_conn.side_effect = lambda datasource, db="": (
            mock_connector2 if datasource == "db2" else mock_connector1
        )

        tool = DBFuncTool(
            mock_db_manager,
            agent_config=mock_agent_config,
            default_datasource="db1",
        )
        # Ignore the construction-time get_conn (primary connector).
        mock_db_manager.get_conn.reset_mock()

        # First call should fetch from db_manager
        conn1 = tool._get_connector("db2")
        assert conn1 is mock_connector2
        assert mock_db_manager.get_conn.call_count == 1

        # Second call should use cache (no additional get_conn call)
        conn1_again = tool._get_connector("db2")
        assert conn1_again is mock_connector2
        assert mock_db_manager.get_conn.call_count == 1  # Still 1, used cache

    def test_get_connector_lru_eviction(self, mock_agent_config):
        """Test that _get_connector evicts least recently used connector."""
        from datus.tools.db_tools.db_manager import DBManager

        mock_db_manager = Mock(spec=DBManager)

        def make_connector(name):
            c = Mock()
            c.dialect = "sqlite"
            c.database_name = name
            c.catalog_name = ""
            c.schema_name = ""
            return c

        connectors = {f"db{i}": make_connector(f"db{i}") for i in range(5)}
        mock_db_manager.first_conn.return_value = connectors["db0"]
        mock_db_manager.get_conn.side_effect = lambda datasource, db="": connectors.get(datasource, connectors["db0"])

        # Update agent_config to have more databases
        mock_agent_config.current_db_configs.return_value = {f"db{i}": {} for i in range(5)}

        tool = DBFuncTool(
            mock_db_manager,
            agent_config=mock_agent_config,
            default_datasource="db0",
            connector_cache_size=3,  # Small cache for testing
        )

        # Cache is keyed by (datasource, database); per-call overrides use database="".
        # Fill cache: db1, db2, db3
        tool._get_connector("db1")
        tool._get_connector("db2")
        tool._get_connector("db3")
        assert len(tool._connector_cache) == 3
        assert list(tool._connector_cache.keys()) == [("db1", ""), ("db2", ""), ("db3", "")]

        # Access db1 again (moves to end)
        tool._get_connector("db1")
        assert list(tool._connector_cache.keys()) == [("db2", ""), ("db3", ""), ("db1", "")]

        # Add db4, should evict db2 (least recently used)
        tool._get_connector("db4")
        assert len(tool._connector_cache) == 3
        assert ("db2", "") not in tool._connector_cache
        assert list(tool._connector_cache.keys()) == [("db3", ""), ("db1", ""), ("db4", "")]

    def test_list_tables_uses_correct_connector(self, mock_agent_config):
        """Test that list_tables uses connector for the specified database."""
        from datus.tools.db_tools.db_manager import DBManager

        mock_db_manager = Mock(spec=DBManager)

        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.database_name = "db1"
        mock_connector.catalog_name = ""
        mock_connector.schema_name = ""
        mock_connector.get_tables.return_value = ["table1", "table2"]
        mock_connector.get_views.return_value = []
        mock_connector.get_materialized_views.return_value = []

        mock_db_manager.first_conn.return_value = mock_connector
        mock_db_manager.get_conn.return_value = mock_connector

        tool = DBFuncTool(
            mock_db_manager,
            agent_config=mock_agent_config,
            default_datasource="db1",
        )

        result = tool.list_tables(database="db1")

        assert result.success == 1
        assert len(result.result) == 2
        mock_connector.get_tables.assert_called_once()

    def test_table_coordinates_use_routed_connector_dialect(self, mock_agent_config, monkeypatch):
        """Secondary datasource identifiers must be parsed with that datasource's dialect."""
        from datus.tools.db_tools.db_manager import DBManager

        primary = Mock()
        primary.dialect = "sqlite"
        primary.database_name = "local"
        primary.catalog_name = ""
        primary.schema_name = ""

        secondary = Mock()
        secondary.dialect = "flexdb"
        secondary.database_name = "project_a"
        secondary.catalog_name = ""
        secondary.schema_name = ""
        secondary.get_schema.return_value = [{"name": "id", "type": "BIGINT"}]
        secondary.get_tables_with_ddl.return_value = [
            {
                "identifier": "project_a.orders",
                "database_name": "project_a",
                "schema_name": "",
                "table_name": "orders",
                "definition": "CREATE TABLE orders (id BIGINT)",
            }
        ]

        db_manager = Mock(spec=DBManager)
        db_manager.get_conn.side_effect = lambda datasource, database="": secondary if datasource == "db2" else primary
        parse_identifier = Mock(
            return_value={
                "catalog_name": "",
                "database_name": "project_a",
                "schema_name": "",
                "table_name": "orders",
            }
        )
        monkeypatch.setattr("datus.tools.func_tool.database.parse_table_name_parts", parse_identifier)

        tool = DBFuncTool(
            db_manager,
            agent_config=mock_agent_config,
            default_datasource="db1",
        )

        assert tool.describe_table("project_a.orders", datasource="db2").success == 1
        assert tool.get_table_ddl("project_a.orders", datasource="db2").success == 1
        assert [item.args for item in parse_identifier.call_args_list] == [
            ("project_a.orders", "flexdb"),
            ("project_a.orders", "flexdb"),
        ]

    def test_read_query_with_database_parameter(self, mock_agent_config):
        """Test that read_query accepts database parameter in multi-connector mode."""
        from datus.tools.db_tools.db_manager import DBManager

        mock_db_manager = Mock(spec=DBManager)

        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.database_name = "db1"
        mock_connector.catalog_name = ""
        mock_connector.schema_name = ""

        mock_result = Mock()
        mock_result.success = True
        mock_result.sql_return = [{"id": 1}]
        mock_connector.execute_query.return_value = mock_result

        mock_db_manager.first_conn.return_value = mock_connector
        mock_db_manager.get_conn.return_value = mock_connector

        tool = DBFuncTool(
            mock_db_manager,
            agent_config=mock_agent_config,
            default_datasource="db1",
        )

        result = tool.read_query("SELECT * FROM test", datasource="db2")

        assert result.success == 1
        # Routing is by datasource key only (one connection per datasource).
        mock_db_manager.get_conn.assert_called_with("db2", "")
        mock_connector.execute_query.assert_called_once()


class TestReadQueryWithSqlFilePath:
    """Test cases for read_query SQL file path support."""

    @pytest.fixture
    def mock_connector(self):
        connector = Mock()
        connector.dialect = "postgresql"
        connector.catalog_name = ""
        connector.database_name = "db1"
        connector.schema_name = "schema1"

        mock_result = Mock()
        mock_result.success = True
        mock_result.sql_return = [{"id": 1, "name": "test"}]
        connector.execute_query.return_value = mock_result
        return connector

    @pytest.fixture
    def db_func_tool(self, mock_connector):
        return DBFuncTool(mock_connector)

    @pytest.mark.ci
    def test_read_query_with_sql_file_path(self, db_func_tool, mock_connector, tmp_path):
        """SQL file path should be read and executed."""
        sql_content = "SELECT id, name FROM users WHERE active = 1;"
        sql_file = tmp_path / "query.sql"
        sql_file.write_text(sql_content, encoding="utf-8")

        # Set project_root to tmp_path via agent_config
        mock_config = Mock(spec=["project_root"])
        mock_config.project_root = str(tmp_path)
        db_func_tool.agent_config = mock_config

        result = db_func_tool.read_query(sql=str(sql_file.relative_to(tmp_path)))

        assert result.success == 1
        mock_connector.execute_query.assert_called_once()
        actual_sql = mock_connector.execute_query.call_args[0][0]
        assert actual_sql == sql_content

    @pytest.mark.ci
    def test_read_query_with_nested_sql_file_path(self, db_func_tool, mock_connector, tmp_path):
        """Nested SQL file path like sql/session_1/task.sql should work."""
        sql_dir = tmp_path / "sql" / "session_1"
        sql_dir.mkdir(parents=True)
        sql_content = "SELECT COUNT(*) FROM orders;"
        sql_file = sql_dir / "task.sql"
        sql_file.write_text(sql_content, encoding="utf-8")

        mock_config = Mock(spec=["project_root"])
        mock_config.project_root = str(tmp_path)
        db_func_tool.agent_config = mock_config

        result = db_func_tool.read_query(sql="sql/session_1/task.sql")

        assert result.success == 1
        actual_sql = mock_connector.execute_query.call_args[0][0]
        assert actual_sql == sql_content

    @pytest.mark.ci
    def test_read_query_with_nonexistent_file(self, db_func_tool, tmp_path):
        """Non-existent SQL file should return error."""
        mock_config = Mock(spec=["project_root"])
        mock_config.project_root = str(tmp_path)
        db_func_tool.agent_config = mock_config

        result = db_func_tool.read_query(sql="nonexistent/query.sql")

        assert result.success == 0
        assert "SQL file not found" in result.error

    @pytest.mark.ci
    def test_read_query_with_inline_sql_unchanged(self, db_func_tool, mock_connector):
        """Inline SQL text should execute as before without file reading."""
        result = db_func_tool.read_query(sql="SELECT 1")

        assert result.success == 1
        mock_connector.execute_query.assert_called_once()
        actual_sql = mock_connector.execute_query.call_args[0][0]
        assert actual_sql == "SELECT 1"

    @pytest.mark.ci
    def test_read_query_with_sql_file_path_whitespace(self, db_func_tool, mock_connector, tmp_path):
        """SQL file path with leading/trailing whitespace should still work."""
        sql_content = "SELECT * FROM products;"
        sql_file = tmp_path / "query.sql"
        sql_file.write_text(sql_content, encoding="utf-8")

        mock_config = Mock(spec=["project_root"])
        mock_config.project_root = str(tmp_path)
        db_func_tool.agent_config = mock_config

        result = db_func_tool.read_query(sql="  query.sql  ")

        assert result.success == 1
        actual_sql = mock_connector.execute_query.call_args[0][0]
        assert actual_sql == sql_content

    @pytest.mark.ci
    def test_read_query_default_workspace_root(self, db_func_tool, mock_connector, tmp_path, monkeypatch):
        """When no agent_config, workspace_root should default to '.'."""
        sql_content = "SELECT 1 AS val;"
        sql_file = tmp_path / "test.sql"
        sql_file.write_text(sql_content, encoding="utf-8")

        db_func_tool.agent_config = None
        monkeypatch.chdir(tmp_path)

        result = db_func_tool.read_query(sql="test.sql")

        assert result.success == 1
        actual_sql = mock_connector.execute_query.call_args[0][0]
        assert actual_sql == sql_content

    @pytest.mark.ci
    def test_resolve_workspace_root_uses_project_root(self, db_func_tool):
        """Test workspace_root resolution: project_root > default."""
        mock_config = Mock(spec=["project_root"])
        mock_config.project_root = "/from/project"
        db_func_tool.agent_config = mock_config
        assert db_func_tool._resolve_workspace_root() == "/from/project"

        db_func_tool.agent_config = None
        assert db_func_tool._resolve_workspace_root() == "."

    @pytest.mark.ci
    def test_resolve_workspace_root_expands_tilde(self, db_func_tool):
        """Test that ~ in project_root is expanded to user home."""
        mock_config = Mock(spec=["project_root"])
        mock_config.project_root = "~/workspace"
        db_func_tool.agent_config = mock_config

        result = db_func_tool._resolve_workspace_root()
        assert result == os.path.expanduser("~/workspace")
        assert "~" not in result


class TestPlanDatasource:
    """``plan_datasource`` is the tool that makes "run report first" affordable.

    It needs no datasource, no connection and no generator on disk - only the DDL - so its
    failures must arrive as a refusal the model can act on rather than an exception.
    """

    PLAN_DDL = (
        "CREATE TABLE customers (customer_id BIGINT PRIMARY KEY, customer_name VARCHAR);"
        "CREATE TABLE orders (order_id BIGINT PRIMARY KEY, order_no VARCHAR, "
        "customer_id BIGINT REFERENCES customers(customer_id), order_time TIMESTAMP, "
        "paid_amount DECIMAL(18,2));"
    )

    def test_returns_the_plan_text_and_the_knobs_it_used(self, db_func_tool):
        result = db_func_tool.plan_datasource(self.PLAN_DDL, rows=30_000, months=9)

        assert result.success == 1
        assert result.result["rows"] == 30_000
        assert result.result["months"] == 9
        plan = result.result["plan"]
        assert "main fact table orders" in plan
        assert "knobs: months=9" in plan

    def test_a_bad_ddl_is_a_refusal_not_an_exception(self, db_func_tool):
        result = db_func_tool.plan_datasource("CREATE TABLE", rows=1000)

        assert result.success == 0
        assert "could not plan this DDL" in result.error

    def test_an_empty_end_date_means_the_default(self, db_func_tool):
        """The tool signature defaults to "" the way the other database tools do."""
        result = db_func_tool.plan_datasource(self.PLAN_DDL, rows=5000, end_date="")

        assert result.success == 1
        assert result.result["end_date"] is None

    def test_a_profile_is_planned_under_and_the_next_step_changes(self, db_func_tool):
        """The profile was deliberately not an argument, and two measured runs reconstructed the
        allocation under their candidate profile in reasoning instead. The literal is the text
        `gen.py` would hold - tuples and a trailing comma included - not only JSON."""
        literal = '{"trend_mom": 0.0, "columns": {"orders.paid_amount": {"range": (10, 20)}},}'
        bare = db_func_tool.plan_datasource(self.PLAN_DDL, rows=30_000, months=9)
        under = db_func_tool.plan_datasource(self.PLAN_DDL, rows=30_000, months=9, profile=literal)

        assert under.success == 1, under.error
        assert under.result["profile_applied"] is True and bare.result["profile_applied"] is False
        assert under.result["plan"] != bare.result["plan"], "the profile has to reach the engine"
        assert "write data/gen.py with exactly this profile" in under.result["next"]
        assert "profile=" in bare.result["next"], "the bare plan points at the profile call"

    @pytest.mark.parametrize(
        ("profile", "fragment"),
        [
            ("[1, 2]", "must be a dict"),
            ('{"trend_mom": 0.0', "could not be parsed"),
            ("__import__('os').system('id')", "could not be parsed"),
        ],
    )
    def test_a_profile_that_is_not_a_dict_literal_is_a_refusal(self, db_func_tool, profile, fragment):
        result = db_func_tool.plan_datasource(self.PLAN_DDL, rows=5000, profile=profile)

        assert result.success == 0
        assert fragment in result.error, result.error

    def test_the_tool_returns_the_skeleton_and_the_next_step(self, db_func_tool):
        """The model follows tool output far more reliably than skill prose.

        Three measured runs read `plan_datasource` and `report` line by line and acted on them,
        while a bold instruction in SKILL.md was ignored each time - so what to do next belongs in
        the result, not only in the document.
        """
        result = db_func_tool.plan_datasource(self.PLAN_DDL, rows=30_000, months=9)

        assert result.success == 1
        assert result.result["profile_skeleton"].startswith("PROFILE = {")
        assert "data/gen.py" in result.result["next"]
        assert "gen.py report" in result.result["next"]


@pytest.mark.parametrize(
    "dialect,capabilities,scope,query,allowed",
    [
        ("postgresql", {"database", "schema"}, "mydb.public.*", 'SELECT * FROM public."orders.daily"', True),
        (
            "postgresql",
            {"database", "schema"},
            'mydb.public."orders.daily"',
            'SELECT * FROM public."orders.daily"',
            True,
        ),
        ("postgresql", {"database", "schema"}, "mydb.public.*", 'SELECT * FROM private."public.payroll"', False),
        ("sqlite", {"database"}, "main.*", "SELECT * FROM private.payroll", False),
        ("sqlite", {"database"}, "main.*", 'SELECT * FROM main."private.payroll"', True),
        ("mysql", {"database"}, "mydb.*", "SELECT * FROM mydb.`orders.daily`", True),
        ("sqlserver", {"database", "schema"}, "mydb.public.*", "SELECT * FROM public.[orders.daily]", True),
        (
            "postgresql",
            {"database", "schema"},
            "mydb.public.*",
            "WITH payroll AS (SELECT 1) SELECT * FROM private.payroll",
            False,
        ),
        (
            "postgresql",
            {"database", "schema"},
            "mydb.public.*",
            "WITH payroll AS (SELECT * FROM public.orders) SELECT * FROM payroll",
            True,
        ),
        (
            "postgresql",
            {"database", "schema"},
            "mydb.public.*",
            "SELECT * FROM private.payroll UNION ALL SELECT * FROM (WITH payroll AS (SELECT 1) SELECT * FROM payroll) q",
            False,
        ),
        (
            "postgresql",
            {"database", "schema"},
            "mydb.public.*",
            "UPDATE private.payroll SET salary=(SELECT COUNT(*) FROM public.orders)",
            False,
        ),
        (
            "postgresql",
            {"database", "schema"},
            "mydb.public.*",
            "INSERT INTO private.payroll SELECT * FROM public.orders",
            False,
        ),
        (
            "postgresql",
            {"database", "schema"},
            "mydb.public.*",
            "DELETE FROM private.payroll WHERE salary IN (SELECT id FROM public.orders)",
            False,
        ),
        (
            "postgresql",
            {"database", "schema"},
            "mydb.public.*",
            "CREATE TABLE private.payroll AS SELECT * FROM public.orders",
            False,
        ),
        (
            "postgresql",
            {"database", "schema"},
            "mydb.public.*",
            "INSERT INTO public.payroll WITH source AS (SELECT * FROM public.orders) SELECT * FROM source",
            True,
        ),
        (
            "duckdb",
            {"schema", "database"},
            "mydb.public.orders",
            "WITH source AS (SELECT id FROM public.orders) SELECT * FROM public.orders o SEMI JOIN source s ON o.id=s.id",
            True,
        ),
        (
            "duckdb",
            {"schema", "database"},
            "mydb.public.orders",
            "WITH source AS (SELECT id FROM public.orders) SELECT * FROM public.orders o SEMI JOIN private.source s ON o.id=s.id",
            False,
        ),
        (
            "duckdb",
            {"schema", "database"},
            "mydb.public.orders",
            "WITH source AS (SELECT id FROM public.orders) SELECT * FROM public.orders o ANTI JOIN source s ON o.id=s.id",
            True,
        ),
        (
            "duckdb",
            {"schema", "database"},
            "mydb.public.orders",
            "WITH source AS (SELECT id FROM public.orders) SELECT * FROM public.orders o ANTI JOIN private.source s ON o.id=s.id",
            False,
        ),
        (
            "postgresql",
            {"schema", "database"},
            "mydb.public.payroll",
            "WITH source AS (SELECT id FROM public.payroll) UPDATE public.payroll SET salary=s.id FROM source s WHERE payroll.id=s.id",
            True,
        ),
        (
            "postgresql",
            {"schema", "database"},
            "mydb.public.payroll",
            "WITH source AS (SELECT id FROM public.payroll) UPDATE public.payroll SET salary=s.id FROM private.source s WHERE payroll.id=s.id",
            False,
        ),
        (
            "sqlite",
            {"database"},
            "main.allowed",
            "WITH payroll AS (SELECT 1 AS x) SELECT COUNT(*) FROM private.payroll CROSS JOIN payroll",
            False,
        ),
        (
            "sqlite",
            {"database"},
            "main.allowed",
            "WITH payroll AS (SELECT 1 AS x) SELECT COUNT(*) FROM payroll CROSS JOIN private.payroll",
            False,
        ),
        (
            "sqlite",
            {"database"},
            "main.allowed",
            "WITH payroll AS (SELECT 1 AS x) SELECT COUNT(*) FROM private.payroll AS payroll CROSS JOIN payroll",
            False,
        ),
        (
            "sqlite",
            {"database"},
            "main.allowed",
            "WITH payroll AS (SELECT 1 AS x) SELECT COUNT(*) FROM orders AS payroll CROSS JOIN payroll",
            False,
        ),
        (
            "postgresql",
            {"schema", "database"},
            "mydb.public.allowed",
            'WITH "Payroll" AS (SELECT 1 AS x) SELECT * FROM Payroll',
            False,
        ),
        (
            "postgresql",
            {"schema", "database"},
            "mydb.public.allowed",
            'WITH Payroll AS (SELECT 1 AS x) SELECT * FROM "Payroll"',
            False,
        ),
        (
            "postgresql",
            {"schema", "database"},
            "mydb.public.allowed",
            "WITH Payroll AS (SELECT 1 AS x) SELECT * FROM payroll",
            True,
        ),
        (
            "postgresql",
            {"schema", "database"},
            "mydb.public.allowed",
            'WITH "payroll" AS (SELECT 1 AS x) SELECT * FROM Payroll',
            True,
        ),
        (
            "snowflake",
            {"schema", "database"},
            "mydb.public.allowed",
            'WITH "payroll" AS (SELECT 1 AS x) SELECT * FROM payroll',
            False,
        ),
        (
            "snowflake",
            {"schema", "database"},
            "mydb.public.allowed",
            'WITH Payroll AS (SELECT 1 AS x) SELECT * FROM "PAYROLL"',
            True,
        ),
        ("sqlite", {"database"}, "main.allowed", 'WITH "Payroll" AS (SELECT 1 AS x) SELECT * FROM PAYROLL', True),
        (
            "postgresql",
            {"schema", "database"},
            "mydb.public.allowed",
            'WITH "Payroll" AS (SELECT 1 AS x) SELECT * FROM Payroll /* sqlglot.meta case_sensitive */',
            False,
        ),
        (
            "sqlite",
            {"database"},
            "main.allowed",
            "WITH seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM seq WHERE n<3) SELECT * FROM seq",
            True,
        ),
        (
            "sqlserver",
            {"schema", "database"},
            "mydb.public.allowed",
            "WITH seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM seq WHERE n<3) SELECT * FROM seq",
            True,
        ),
        (
            "snowflake",
            {"schema", "database"},
            "mydb.public.allowed",
            "WITH seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM seq WHERE n<3) SELECT * FROM seq",
            True,
        ),
        (
            "oracle",
            {"schema", "database"},
            "mydb.public.allowed",
            "WITH seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM seq WHERE n<3) SELECT * FROM seq",
            True,
        ),
        (
            "postgresql",
            {"schema", "database"},
            "mydb.public.allowed",
            "WITH seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM seq WHERE n<3) SELECT * FROM seq",
            False,
        ),
        (
            "duckdb",
            {"schema", "database"},
            "mydb.public.allowed",
            "WITH seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM seq WHERE n<3) SELECT * FROM seq",
            False,
        ),
        (
            "postgresql",
            {"schema", "database"},
            "mydb.public.allowed",
            "WITH RECURSIVE seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM seq WHERE n<3) SELECT * FROM seq",
            True,
        ),
        (
            "postgresql",
            {"schema", "database"},
            "mydb.public.orders",
            "WITH payroll AS (SELECT 1 AS id) SELECT id INTO payroll FROM payroll",
            False,
        ),
        (
            "sqlserver",
            {"schema", "database"},
            "mydb.public.orders",
            "WITH payroll AS (SELECT 1 AS id) SELECT id INTO payroll FROM payroll",
            False,
        ),
        (
            "postgresql",
            {"schema", "database"},
            "mydb.public.orders",
            "WITH payroll AS (SELECT 1 AS id) SELECT id INTO private.payroll FROM payroll",
            False,
        ),
        (
            "postgresql",
            {"schema", "database"},
            "mydb.public.orders",
            "WITH orders AS (SELECT 1 AS id) SELECT id INTO orders FROM orders",
            True,
        ),
    ],
)
def test_sql_scope_preserves_physical_identifier_boundaries(monkeypatch, dialect, capabilities, scope, query, allowed):
    tool = TestCheckSqlTableScopeDialects._make_tool(
        monkeypatch,
        dialect,
        capabilities,
        {scope},
        database_name="main" if dialect == "sqlite" else "mydb",
        schema_name="public",
    )
    assert (tool._check_sql_table_scope(query) == []) is allowed
