"""
Test cases for DBFuncTool compressor model_name initialization and execute_ddl.
"""

import json
import re
from collections import OrderedDict
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from datus.configuration.agent_config import DbConfig
from datus.tools.db_tools.db_manager import DBManager
from datus.tools.func_tool.base import FuncToolResult
from datus.tools.func_tool.database import DBFuncTool
from datus.tools.registry.contracts import tool_contract
from datus.utils.exceptions import DatusException
from datus.utils.path_manager import DatusPathManager

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def logged_fields(text: str) -> dict:
    """Structured field/value pairs from captured log output.

    Normalizes away the two things that vary with how structlog happens to be
    rendering — ANSI colour codes, and ``key=value`` vs ``'key': 'value'`` — so
    a test can assert the field it cares about exactly, instead of hedging with
    ``assert a in text or b in text``.
    """
    plain = _ANSI.sub("", text)
    fields = dict(re.findall(r"(\w+)=(\S+)", plain))
    fields.update(re.findall(r"'(\w+)': '([^']*)'", plain))
    return fields


def _mock_agent_config(**attrs) -> Mock:
    """A ``Mock`` AgentConfig with the hardening switches pinned off.

    A bare ``Mock()`` returns a truthy ``Mock`` for EVERY attribute, so it
    silently opts into any boolean security flag ``DBFuncTool`` reads off the
    config — today that is ``sql_read_only``, which would flip these tools into
    rejecting mode and fail write-path tests for a reason that has nothing to do
    with what they assert. (``_coerce_bool`` does not rescue this: a ``Mock``
    misses its ``None``/``bool``/``str`` branches and falls through to
    ``bool(value)``.) Pin the switches once here so the next flag does not
    re-break the same eleven tests.
    """
    config = Mock()
    config.sql_read_only = False
    config.policy_context = {}
    # PolicyRuntime treats ``active_plugin_names`` as an optional AgentConfig
    # protocol method.  A bare Mock fabricates that method and returns another
    # Mock, which is not a valid iterable once an earlier test has populated
    # the plugin registry.  Pin the protocol result just as we pin boolean
    # security switches above so this helper behaves like an AgentConfig with
    # no active plugins.
    config.active_plugin_names.return_value = set()
    config.get_plugin_profile.return_value = {}
    for key, value in attrs.items():
        setattr(config, key, value)
    return config


def test_accessible_db_types_use_configured_adapter_before_connector_fallback():
    config = _mock_agent_config(current_datasource="sales")
    configs = {"sales": DbConfig(type="sqlserver"), "warehouse": {"type": "greenplum"}}
    config.current_db_configs.return_value = configs
    manager = Mock(spec=DBManager)
    connector = Mock(dialect="postgresql")
    connector.get_type.return_value = "postgres"
    manager.get_conn.return_value = connector
    with patch("datus.tools.func_tool.database.SchemaWithValueRAG"):
        tool = DBFuncTool(manager, agent_config=config, default_datasource="warehouse")
    assert tool.accessible_db_types == ("greenplum", "mssql")
    del configs["warehouse"]
    assert tool.accessible_db_types == ("postgresql", "mssql")


def test_single_connector_without_get_type_uses_its_dialect():
    connector = SimpleNamespace(dialect="ClickZetta")
    config = _mock_agent_config(current_datasource="other")
    with patch("datus.tools.func_tool.database.SchemaWithValueRAG"):
        tool = DBFuncTool(connector, agent_config=config)
    assert tool.accessible_db_types == ("clickzetta",)
    config.current_db_configs.assert_not_called()


class TestDBFuncToolSemanticProfileStore:
    """The semantic profile store is optional."""

    def test_table_semantic_profile_store_disabled_when_size_probe_fails(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []

        mock_config = _mock_agent_config()
        mock_config.active_model.return_value.model = "gpt-4o"
        mock_config.project_name = "project"

        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_profile,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            mock_profile.return_value.get_size.side_effect = RuntimeError("storage unavailable")

            tool = DBFuncTool(mock_connector, agent_config=mock_config)

        assert tool.has_semantic_datasets is False
        assert tool._semantic_datasets is None


class TestDBFuncToolExecuteDDL:
    """Tests for DBFuncTool.execute_ddl method."""

    def _make_tool(self, connector):
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(connector)

    def test_execute_ddl_success(self):
        """Test successful DDL execution."""
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        ddl_result = Mock()
        ddl_result.success = True
        mock_connector.execute_ddl.return_value = ddl_result

        tool = self._make_tool(mock_connector)
        result = tool.execute_ddl("CREATE TABLE test (id INT)")

        assert result.success == 1
        assert result.result["message"] == "DDL executed successfully"
        assert result.result["sql"] == "CREATE TABLE test (id INT)"

    def test_execute_ddl_failure(self):
        """Test DDL execution returning error."""
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        ddl_result = Mock()
        ddl_result.success = False
        ddl_result.error = "table already exists"
        mock_connector.execute_ddl.return_value = ddl_result

        tool = self._make_tool(mock_connector)
        result = tool.execute_ddl("CREATE TABLE test (id INT)")

        assert result.success == 0
        assert "table already exists" in result.error

    def test_execute_ddl_unsupported(self):
        """Test DDL on connector without execute_ddl support."""
        mock_connector = Mock(spec=[])  # No attributes at all
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases = Mock(return_value=[])

        tool = self._make_tool(mock_connector)
        result = tool.execute_ddl("CREATE TABLE test (id INT)")

        assert result.success == 0
        assert "does not support DDL" in result.error

    def test_execute_ddl_not_in_available_tools(self):
        """Verify that execute_ddl is NOT in the default available_tools() list."""
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []

        tool = self._make_tool(mock_connector)
        tool_names = [t.name for t in tool.available_tools()]

        assert "execute_ddl" not in tool_names

    def test_execute_ddl_exception_handling(self):
        """Test DDL execution when connector raises an exception."""
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        mock_connector.execute_ddl.side_effect = RuntimeError("connection lost")

        tool = self._make_tool(mock_connector)
        result = tool.execute_ddl("CREATE TABLE test (id INT)")

        assert result.success == 0
        assert "connection lost" in result.error


class TestExecuteDDLStatementValidation:
    """Tests for execute_ddl SQL statement type validation."""

    def _make_tool(self, connector=None):
        if connector is None:
            connector = Mock()
            connector.dialect = "sqlite"
            connector.get_databases.return_value = []
            ddl_result = Mock()
            ddl_result.success = True
            connector.execute_ddl.return_value = ddl_result
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(connector, default_datasource="warehouse")

    @pytest.mark.parametrize(
        "sql",
        [
            "CREATE TABLE test (id INT)",
            "CREATE TABLE IF NOT EXISTS test (id INT)",
            "CREATE TABLE test AS SELECT * FROM other",
            "CREATE SCHEMA staging",
            "CREATE SCHEMA IF NOT EXISTS staging",
            "DROP SCHEMA staging",
            "DROP SCHEMA IF EXISTS staging",
            "CREATE DATABASE blockchain",
            "CREATE DATABASE IF NOT EXISTS blockchain",
            "DROP DATABASE blockchain",
            "DROP DATABASE IF EXISTS blockchain",
            "  CREATE TABLE test (id INT)",
            "ALTER TABLE test ADD COLUMN name TEXT",
            "DROP TABLE test",
            "DROP TABLE IF EXISTS test",
            "CREATE VIEW v AS SELECT 1",
            "DROP VIEW v",
            "CREATE OR REPLACE VIEW v AS SELECT 1",
            "CREATE TEMPORARY TABLE tmp AS SELECT 1",
            "CREATE TEMP TABLE tmp (id INT)",
            # Non-read, non-DML statements no longer pre-rejected — permission
            # gates them, the tool executes whatever the engine accepts.
            "TRUNCATE TABLE users",
            "GRANT ALL ON users TO public",
            "CREATE INDEX idx ON users (id)",
            "MERGE INTO target t USING source s ON t.id = s.id WHEN MATCHED THEN UPDATE SET name = s.name",
        ],
    )
    def test_allowed_ddl_statements(self, sql):
        """Non-read, non-DML statements pass validation and execute."""
        tool = self._make_tool()
        result = tool.execute_ddl(sql)
        assert result.success == 1

    @pytest.mark.parametrize(
        ("sql", "expected"),
        [
            ("SELECT * FROM users", "read path"),
            ("INSERT INTO users VALUES (1, 'test')", "write path"),
            ("UPDATE users SET name='x'", "write path"),
            ("DELETE FROM users", "write path"),
        ],
    )
    def test_read_and_dml_rejected_from_ddl_path(self, sql, expected):
        """Read-only and DML statements have dedicated paths and are refused here."""
        tool = self._make_tool()
        result = tool.execute_ddl(sql)
        assert result.success == 0
        assert expected in result.error

    def test_rejected_multi_statement(self):
        """Multi-statement SQL should be rejected."""
        tool = self._make_tool()
        result = tool.execute_ddl("CREATE TABLE t1 (id INT); DROP TABLE users")
        assert result.success == 0
        assert "Multi-statement" in result.error

    def test_rejected_empty_sql(self):
        """Empty SQL should be rejected."""
        tool = self._make_tool()
        result = tool.execute_ddl("   ")
        assert result.success == 0
        assert "Empty SQL" in result.error

    def test_sql_comments_stripped(self):
        """SQL comments should be stripped before validation."""
        tool = self._make_tool()
        result = tool.execute_ddl("-- comment\nCREATE TABLE test (id INT)")
        assert result.success == 1


class TestDBFuncToolExecuteWrite:
    """Tests for DBFuncTool.execute_write method."""

    def _make_tool(self, connector=None):
        if connector is None:
            connector = Mock()
            connector.dialect = "sqlite"
            connector.get_databases.return_value = []
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(connector, default_datasource="warehouse")

    def test_execute_write_insert_success(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        write_result = Mock(success=True, row_count=2)
        mock_connector.execute_insert.return_value = write_result

        tool = self._make_tool(mock_connector)
        result = tool.execute_write("INSERT INTO users VALUES (1), (2)")

        assert result.success == 1
        assert result.result["sql_type"] == "insert"
        assert result.result["row_count"] == 2

    def test_execute_write_update_success(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        write_result = Mock(success=True, row_count=3)
        mock_connector.execute_update.return_value = write_result

        tool = self._make_tool(mock_connector)
        result = tool.execute_write("UPDATE users SET active = 1")

        assert result.success == 1
        assert result.result["sql_type"] == "update"
        assert result.result["row_count"] == 3

    def test_execute_write_delete_success(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        write_result = Mock(success=True, row_count=1)
        mock_connector.execute_delete.return_value = write_result

        tool = self._make_tool(mock_connector)
        result = tool.execute_write("DELETE FROM users WHERE id = 1")

        assert result.success == 1
        assert result.result["sql_type"] == "delete"
        assert result.result["row_count"] == 1

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM users",
            "CREATE TABLE users (id INT)",
            "ALTER TABLE users ADD COLUMN email TEXT",
        ],
    )
    def test_execute_write_rejects_non_dml(self, sql):
        tool = self._make_tool()
        result = tool.execute_write(sql)

        assert result.success == 0
        assert "Only single-statement writes" in result.error

    def test_execute_write_rejects_merge_for_now(self):
        tool = self._make_tool()
        result = tool.execute_write(
            "MERGE INTO target t USING source s ON t.id = s.id WHEN MATCHED THEN UPDATE SET name = s.name"
        )

        assert result.success == 0
        assert "MERGE statements are not supported" in result.error

    def test_execute_write_rejects_multi_statement(self):
        tool = self._make_tool()
        result = tool.execute_write("INSERT INTO users VALUES (1); DELETE FROM users")

        assert result.success == 0
        assert "Multi-statement" in result.error

    def test_execute_write_rejects_empty_sql(self):
        tool = self._make_tool()
        result = tool.execute_write("   ")

        assert result.success == 0
        assert "Empty SQL" in result.error

    def test_execute_write_supports_sql_file_path(self, tmp_path):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        write_result = Mock(success=True, row_count=1)
        mock_connector.execute_insert.return_value = write_result

        sql_file = tmp_path / "insert.sql"
        sql_file.write_text("INSERT INTO users VALUES (1)", encoding="utf-8")

        mock_config = _mock_agent_config()
        mock_config.active_model.return_value.model = "gpt-5.4"
        mock_config.project_root = str(tmp_path)

        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(mock_connector, agent_config=mock_config)

        result = tool.execute_write("insert.sql")

        assert result.success == 1
        assert result.result["sql"] == "INSERT INTO users VALUES (1)"

    def test_execute_write_honors_min_rows(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        write_result = Mock(success=True, row_count=1)
        mock_connector.execute_update.return_value = write_result

        tool = self._make_tool(mock_connector)
        result = tool.execute_write("UPDATE users SET active = 1", min_rows=2)

        assert result.success == 0
        assert "below min_rows=2" in result.error
        assert "already been committed" in result.error

    def test_execute_write_honors_max_rows(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        write_result = Mock(success=True, row_count=5)
        mock_connector.execute_delete.return_value = write_result

        tool = self._make_tool(mock_connector)
        result = tool.execute_write("DELETE FROM users", max_rows=3)

        assert result.success == 0
        assert "above max_rows=3" in result.error
        assert "already been committed" in result.error

    def test_execute_write_connector_failure(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        write_result = Mock(success=False, error="constraint violation")
        mock_connector.execute_insert.return_value = write_result

        tool = self._make_tool(mock_connector)
        result = tool.execute_write("INSERT INTO users VALUES (1)")

        assert result.success == 0
        assert "constraint violation" in result.error

    def test_execute_write_dry_run_not_supported_yet(self):
        tool = self._make_tool()
        result = tool.execute_write("INSERT INTO users VALUES (1)", dry_run=True)

        assert result.success == 0
        assert "dry_run is not supported yet" in result.error

    def test_execute_write_not_in_available_tools(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []

        tool = self._make_tool(mock_connector)
        tool_names = [t.name for t in tool.available_tools()]

        assert "execute_write" not in tool_names

    def test_execute_write_missing_method(self):
        """Connector that doesn't support the write method should return error."""
        mock_connector = Mock(spec=["dialect", "get_databases"])  # no execute_insert/update/delete
        mock_connector.dialect = "generic"
        mock_connector.get_databases.return_value = []
        tool = self._make_tool(mock_connector)
        result = tool.execute_write("INSERT INTO t VALUES (1)")
        assert result.success == 0
        assert "does not support INSERT operations" in result.error

    def test_execute_write_exception_during_execution(self):
        """Connector that raises during execution should return error."""
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        mock_connector.execute_insert.side_effect = RuntimeError("connection reset")

        tool = self._make_tool(mock_connector)
        result = tool.execute_write("INSERT INTO t VALUES (1)")
        assert result.success == 0
        assert "failed" in result.error.lower()


class TestDescribeTableDuckDBSchemaPrefix:
    """Verify that describe_table correctly splits 'schema.table' for DuckDB."""

    def _make_duckdb_tool(self):
        mock_connector = Mock()
        mock_connector.dialect = "duckdb"
        mock_connector.get_databases.return_value = []
        # DuckDB get_schema returns column dicts
        mock_connector.get_schema.return_value = [
            {"name": "stage_id", "type": "INTEGER", "comment": ""},
            {"name": "name", "type": "VARCHAR", "comment": ""},
        ]
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(mock_connector), mock_connector

    def test_describe_table_dotted_name_splits_schema_and_table(self):
        """describe_table('raw.stage') must call get_schema with schema_name='raw', table_name='stage'."""
        tool, mock_connector = self._make_duckdb_tool()
        result = tool.describe_table(table_name="raw.stage")

        assert result.success == 1, f"Expected success but got error: {result.error}"
        assert len(result.result.get("columns", [])) == 2

        mock_connector.get_schema.assert_called_once()
        call_kwargs = mock_connector.get_schema.call_args
        # Accept both positional and keyword invocation
        kwargs = call_kwargs.kwargs if call_kwargs.kwargs else {}
        args = call_kwargs.args if call_kwargs.args else ()
        # Reconstruct as keyword map (get_schema signature: catalog, database, schema_name, table_name)
        param_names = ["catalog_name", "database_name", "schema_name", "table_name"]
        effective = dict(zip(param_names, args))
        effective.update(kwargs)

        assert effective.get("schema_name") == "raw", (
            f"Expected schema_name='raw', got {effective.get('schema_name')!r}"
        )
        assert effective.get("table_name") == "stage", (
            f"Expected table_name='stage', got {effective.get('table_name')!r}"
        )

    def test_describe_table_plain_name_uses_default_schema(self):
        """describe_table('stage') must call get_schema with table_name='stage' (no schema split)."""
        tool, mock_connector = self._make_duckdb_tool()
        result = tool.describe_table(table_name="stage")

        assert result.success == 1, f"Expected success but got error: {result.error}"

        mock_connector.get_schema.assert_called_once()
        call_kwargs = mock_connector.get_schema.call_args
        kwargs = call_kwargs.kwargs if call_kwargs.kwargs else {}
        args = call_kwargs.args if call_kwargs.args else ()
        param_names = ["catalog_name", "database_name", "schema_name", "table_name"]
        effective = dict(zip(param_names, args))
        effective.update(kwargs)

        assert effective.get("table_name") == "stage", (
            f"Expected table_name='stage', got {effective.get('table_name')!r}"
        )

    def test_describe_table_explicit_schema_name_overrides(self):
        """describe_table('stage', schema_name='raw') must use schema_name='raw'."""
        tool, mock_connector = self._make_duckdb_tool()
        result = tool.describe_table(table_name="stage", schema_name="raw")

        assert result.success == 1, f"Expected success but got error: {result.error}"

        mock_connector.get_schema.assert_called_once()
        call_kwargs = mock_connector.get_schema.call_args
        kwargs = call_kwargs.kwargs if call_kwargs.kwargs else {}
        args = call_kwargs.args if call_kwargs.args else ()
        param_names = ["catalog_name", "database_name", "schema_name", "table_name"]
        effective = dict(zip(param_names, args))
        effective.update(kwargs)

        assert effective.get("schema_name") == "raw"
        assert effective.get("table_name") == "stage"


class TestDescribeTableConstraintPassthrough:
    """describe_table must surface connector-reported constraint facts.

    Connectors return ``pk`` / ``nullable`` / ``default_value`` per column
    (see e.g. the PostgreSQL connector); describe_table must pass the
    informative values through instead of dropping them. ``pk=False`` and
    ``nullable=True`` are NOT emitted: several connectors hardcode those
    when the engine exposes no constraint metadata, so they mean "unknown".
    """

    def _make_tool(self, schema_rows):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        mock_connector.get_schema.return_value = schema_rows
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(mock_connector)

    def test_pk_and_not_null_surfaced_from_connector_rows(self):
        """pk=True and nullable=False pass through; pk=False / nullable=True are omitted as unknown."""
        # Row shape mirrors real connector get_schema output (cid/name/type/nullable/default_value/pk/comment)
        tool = self._make_tool(
            [
                {
                    "cid": 0,
                    "name": "etl_dt",
                    "type": "date",
                    "nullable": False,
                    "default_value": None,
                    "pk": True,
                    "comment": "snapshot date",
                },
                {
                    "cid": 1,
                    "name": "org_no",
                    "type": "character varying",
                    "nullable": True,
                    "default_value": None,
                    "pk": False,
                    "comment": None,
                },
            ]
        )
        result = tool.describe_table("t")

        assert result.success == 1, f"Expected success but got error: {result.error}"
        cols = {c["name"]: c for c in result.result["columns"]}
        assert cols["etl_dt"]["pk"] is True
        assert cols["etl_dt"]["nullable"] is False
        assert "pk" not in cols["org_no"], "pk=False must be omitted (means unknown, not verified absent)"
        assert "nullable" not in cols["org_no"], "nullable=True is uninformative and must be omitted"

    def test_sqlite_integer_pk_positions_normalized_to_true(self):
        """SQLite PRAGMA reports pk as 1-based composite-key position; any positive value means key."""
        tool = self._make_tool(
            [
                {"cid": 0, "name": "etl_dt", "type": "DATE", "nullable": False, "default_value": None, "pk": 1},
                {"cid": 1, "name": "org_no", "type": "TEXT", "nullable": False, "default_value": None, "pk": 2},
                {"cid": 2, "name": "amount", "type": "REAL", "nullable": True, "default_value": None, "pk": 0},
            ]
        )
        result = tool.describe_table("t")

        assert result.success == 1, f"Expected success but got error: {result.error}"
        cols = {c["name"]: c for c in result.result["columns"]}
        assert cols["etl_dt"]["pk"] is True
        assert cols["org_no"]["pk"] is True
        assert "pk" not in cols["amount"]

    def test_default_value_surfaced_only_when_defined(self):
        """Non-empty default_value passes through as str; None and empty string are omitted."""
        tool = self._make_tool(
            [
                {"name": "status", "type": "TEXT", "comment": "", "default_value": "'new'"},
                {"name": "qty", "type": "INTEGER", "comment": "", "default_value": 0},
                {"name": "note", "type": "TEXT", "comment": "", "default_value": None},
                {"name": "tag", "type": "TEXT", "comment": "", "default_value": ""},
            ]
        )
        result = tool.describe_table("t")

        assert result.success == 1, f"Expected success but got error: {result.error}"
        cols = {c["name"]: c for c in result.result["columns"]}
        assert cols["status"]["default_value"] == "'new'"
        assert cols["qty"]["default_value"] == "0"
        assert "default_value" not in cols["note"]
        assert "default_value" not in cols["tag"]

    def test_legacy_connector_rows_produce_unchanged_shape(self):
        """Connectors returning only name/type/comment must yield exactly the pre-existing column shape."""
        tool = self._make_tool([{"name": "a", "type": "INTEGER", "comment": "ident"}])
        result = tool.describe_table("t")

        assert result.success == 1, f"Expected success but got error: {result.error}"
        assert result.result["columns"] == [{"name": "a", "type": "INTEGER", "comment": "ident"}]

    def test_constraint_facts_coexist_with_semantic_enrichment(self):
        """pk passthrough and semantic-model enrichment must land on the same column dict."""
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        mock_connector.get_schema.return_value = [
            {"name": "order_id", "type": "INTEGER", "comment": "", "pk": True, "nullable": False},
            {"name": "amount", "type": "DOUBLE", "comment": "", "pk": False, "nullable": True},
        ]

        tool = DBFuncTool(mock_connector)
        tool._semantic_datasets = Mock()
        tool.has_semantic_models = True
        tool._semantic_storage = Mock()
        tool._semantic_datasets.get_table_projection.return_value = {
            "semantic_model_name": "shop",
            "dataset_name": "orders",
            "source_table": "orders",
            "description": "Orders dataset",
            "ai_context_json": "",
            "fields": [
                {
                    "name": "order_id",
                    "expr": "order_id",
                    "is_primary_key": True,
                    "description": "Order key",
                },
                {"name": "amount", "expr": "amount", "description": "Order amount"},
            ],
            "relationships": [],
            "alternatives": [],
            "yaml_path": "/tmp/orders.yml",
        }

        result = tool.describe_table("orders")

        assert result.success == 1, f"Expected success but got error: {result.error}"
        cols = {c["name"]: c for c in result.result["columns"]}
        assert cols["order_id"]["pk"] is True
        assert cols["order_id"]["nullable"] is False
        assert cols["order_id"]["semantic_role"] == "primary_key"
        assert "pk" not in cols["amount"]
        assert cols["amount"]["semantic_role"] == "field"


class TestDescribeTableSemanticProfile:
    def test_describe_table_enriches_from_table_semantic_profile(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        mock_connector.get_schema.return_value = [
            {"name": "order_id", "type": "INTEGER", "comment": ""},
            {"name": "order_date", "type": "DATE", "comment": ""},
            {"name": "amount", "type": "DOUBLE", "comment": ""},
        ]

        tool = DBFuncTool(mock_connector)
        tool._semantic_datasets = Mock()
        tool.has_semantic_models = True
        tool._semantic_storage = Mock()
        tool._semantic_datasets.get_table_projection.return_value = {
            "semantic_model_name": "shop",
            "dataset_name": "orders",
            "source_table": "orders",
            "description": "Orders dataset",
            "ai_context_json": '{"synonyms": ["purchases"]}',
            "fields": [
                {"name": "order_id", "expr": "order_id", "is_primary_key": True, "description": "Order key"},
                {
                    "name": "order_date",
                    "expr": "order_date",
                    "is_dimension": True,
                    "is_time": True,
                    "description": "Order date",
                },
                {"name": "amount", "expr": "amount", "description": "Order amount"},
            ],
            "relationships": [{"name": "orders_to_customers", "to_dataset": "customers"}],
            "alternatives": [],
            "yaml_path": "/tmp/orders.yml",
        }

        result = tool.describe_table("orders")

        assert result.success == 1
        tool._semantic_storage.get_semantic_model.assert_not_called()
        assert result.result["table"] == {
            "name": "orders",
            "description": "Orders dataset",
            "ai_context": {"synonyms": ["purchases"]},
        }
        assert result.result["semantic"]["relationships"][0]["name"] == "orders_to_customers"
        assert "filters" not in result.result["semantic"]
        assert "semantic_model_name" not in result.result["semantic"]
        assert "dataset_name" not in result.result["semantic"]
        assert "yaml_path" not in result.result["semantic"]
        columns = {col["name"]: col for col in result.result["columns"]}
        assert columns["order_id"]["semantic_role"] == "primary_key"
        assert "is_entity_key" not in columns["order_id"]
        assert columns["order_date"]["is_dimension"] is True
        assert columns["order_date"]["semantic_role"] == "time_dimension"
        assert columns["amount"]["semantic_role"] == "field"
        assert "is_measure" not in columns["amount"]
        assert columns["amount"]["comment"] == "Order amount"

    def test_describe_table_falls_back_to_the_dataset_name_when_unnamed(self):
        """A dataset row always names the table; the model name is the last resort."""
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        mock_connector.get_schema.return_value = [{"name": "order_id", "type": "INTEGER", "comment": ""}]

        tool = DBFuncTool(mock_connector)
        tool._semantic_datasets = Mock()
        tool._semantic_datasets.get_table_projection.return_value = {
            "semantic_model_name": "orders_analytics",
            "dataset_name": "",
            "source_table": "orders",
            "description": "Orders",
            "fields": [],
            "relationships": [],
            "alternatives": [],
        }

        result = tool.describe_table("orders")

        assert result.success == 1
        assert result.result["table"]["name"] == "orders_analytics"


class TestDescribeTableMultipleDatasets:
    """One physical table may be modelled by several semantic models.

    The primary dataset alone supplies the meaning; the rest are navigation.
    Merging them would assert a join graph that exists in neither model, since
    OSI relationships reference dataset names local to their own model.
    """

    def _make_tool(self, projection):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        mock_connector.get_schema.return_value = [
            {"name": "order_id", "type": "INTEGER", "comment": ""},
            {"name": "amount", "type": "DOUBLE", "comment": ""},
        ]
        tool = DBFuncTool(mock_connector)
        tool._semantic_datasets = Mock()
        tool._semantic_datasets.get_table_projection.return_value = projection
        return tool

    @staticmethod
    def _dataset_row(model, *, description):
        return {
            "semantic_model_name": model,
            "dataset_name": "orders",
            "source_table": "orders",
            "description": description,
            "ai_context_json": "",
            "yaml_path": f"/tmp/{model}.yml",
        }

    def _projection(self, *, with_alternative: bool):
        return {
            **self._dataset_row("fulfillment", description="Orders being shipped"),
            "fields": [{"name": "amount", "expr": "amount", "description": "Shipped amount"}],
            "relationships": [{"name": "orders_to_shipments", "from_dataset": "orders", "to_dataset": "shipments"}],
            "alternatives": [self._dataset_row("sales", description="Orders booked")] if with_alternative else [],
        }

    def test_single_dataset_output_carries_no_disambiguation_keys(self):
        """The common case must stay byte-identical for existing consumers."""
        tool = self._make_tool(self._projection(with_alternative=False))

        table = tool.describe_table("orders").result["table"]

        assert "alternatives" not in table
        assert "semantic_model" not in table

    def test_primary_dataset_alone_supplies_meaning(self):
        tool = self._make_tool(self._projection(with_alternative=True))

        result = tool.describe_table("orders").result

        assert result["table"]["description"] == "Orders being shipped"
        assert result["table"]["semantic_model"] == "fulfillment"
        columns = {col["name"]: col for col in result["columns"]}
        assert columns["amount"]["semantic_description"] == "Shipped amount"

    def test_relationships_are_never_merged_across_models(self):
        tool = self._make_tool(self._projection(with_alternative=True))

        relationships = tool.describe_table("orders").result["semantic"]["relationships"]

        assert relationships == [{"name": "orders_to_shipments", "from_dataset": "orders", "to_dataset": "shipments"}]

    def test_other_models_are_surfaced_as_navigation(self):
        tool = self._make_tool(self._projection(with_alternative=True))

        alternatives = tool.describe_table("orders").result["table"]["alternatives"]

        assert alternatives == [
            {
                "semantic_model": "sales",
                "dataset": "orders",
                "description": "Orders booked",
                "yaml_path": "/tmp/sales.yml",
            }
        ]

    def test_semantic_model_argument_is_passed_down_to_storage(self):
        tool = self._make_tool(self._projection(with_alternative=False))

        tool.describe_table("orders", semantic_model="sales")

        assert tool._semantic_datasets.get_table_projection.call_args.kwargs["semantic_model"] == "sales"

    def test_a_model_that_does_not_describe_the_table_is_an_error(self):
        """Degrading to physical columns would read as "this table has no
        semantic model", which sends the caller off to guess at raw columns
        when the name is merely misspelled."""
        tool = self._make_tool(self._projection(with_alternative=True))
        tool._semantic_datasets.get_table_projection.return_value = None
        tool._semantic_datasets.list_datasets.return_value = [
            {"semantic_model_name": "fulfillment"},
            {"semantic_model_name": "sales"},
        ]

        result = tool.describe_table("orders", semantic_model="salez")

        assert result.success == 0
        assert "salez" in result.error
        assert "fulfillment" in result.error and "sales" in result.error

    def test_an_unmodelled_table_still_degrades_to_physical_columns(self):
        """No model names to offer means the table simply is not modelled, so
        the physical schema is the honest answer rather than an error."""
        tool = self._make_tool(self._projection(with_alternative=True))
        tool._semantic_datasets.get_table_projection.return_value = None
        tool._semantic_datasets.list_datasets.return_value = []

        result = tool.describe_table("orders", semantic_model="sales")

        assert result.success == 1
        assert "table" not in result.result


class TestDescribeTableWithoutProjection:
    """After an upgrade the projection starts empty until it is re-synced.

    describe_table must degrade to the physical schema rather than fail, and
    must say how to restore the semantics instead of going silent.
    """

    def _make_tool(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        mock_connector.get_schema.return_value = [{"name": "order_id", "type": "INTEGER", "comment": ""}]
        tool = DBFuncTool(mock_connector)
        tool._semantic_datasets = Mock()
        tool._semantic_datasets.get_table_projection.return_value = None
        return tool

    def test_empty_projection_degrades_to_physical_schema(self):
        result = self._make_tool().describe_table("orders")

        assert result.success == 1
        assert result.result["columns"] == [{"name": "order_id", "type": "INTEGER", "comment": ""}]
        assert "table" not in result.result
        assert "semantic" not in result.result

    def test_stale_projection_is_reported_once_per_project(self, tmp_path):
        from datus.tools.func_tool import database as database_module

        config = SimpleNamespace(
            project_name="shop",
            current_datasource="sales",
            path_manager=DatusPathManager(datus_home=tmp_path, project_root=tmp_path),
        )
        model_dir = tmp_path / "subject" / "semantic_models" / "sales"

        with (
            patch("datus.storage.registry.get_storage") as get_storage,
            patch.object(database_module, "_STALE_PROJECTION_WARNED", set()),
            patch.object(database_module, "logger") as mock_logger,
        ):
            get_storage.return_value._count_rows.return_value = 0
            database_module._warn_once_if_projection_is_stale(config)

            assert not model_dir.exists()
            mock_logger.warning.assert_not_called()

            model_dir.mkdir(parents=True)
            (model_dir / "orders.yaml").write_text("name: orders\ndatasets: []\n", encoding="utf-8")
            database_module._warn_once_if_projection_is_stale(config)
            database_module._warn_once_if_projection_is_stale(config)

        assert mock_logger.warning.call_count == 1
        assert "sync-yaml" in mock_logger.warning.call_args.args[0]


class TestSearchTableWithSharedTable:
    """A table modelled by two semantic models must not break table discovery.

    The pre-profile lookup raises in exactly that case, and search_table had no
    inner guard, so a single shared table failed the entire search.
    """

    def _make_tool(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        tool = DBFuncTool(mock_connector)
        tool.has_schema = True
        tool.schema_rag = Mock()
        tool.schema_rag.search_similar.return_value = (Mock(num_rows=1), None)
        tool._metadata_search_rows = Mock(
            return_value=[
                {
                    "catalog_name": "",
                    "database_name": "shop",
                    "schema_name": "",
                    "table_name": "orders",
                    "identifier": "shop.orders",
                    "description": "raw metadata description",
                }
            ]
        )
        tool._sample_rows_by_identifier = Mock(return_value={})
        tool._search_table_result_row = lambda row, _samples: row
        return tool

    def test_search_survives_a_table_owned_by_two_models(self):
        tool = self._make_tool()
        tool._semantic_datasets = Mock()
        tool._semantic_datasets.list_datasets.return_value = [
            {"semantic_model_name": "fulfillment", "dataset_name": "orders", "description": "Orders being shipped"},
            {"semantic_model_name": "sales", "dataset_name": "orders", "description": "Orders booked"},
        ]

        result = tool.search_table("orders")

        assert result.success == 1
        assert result.result["metadata"][0]["description"] == "Orders being shipped"

    def test_raising_legacy_lookup_does_not_fail_the_search(self):
        tool = self._make_tool()
        tool._semantic_datasets = None
        tool.has_semantic_models = True
        tool._semantic_storage = Mock()
        tool._semantic_storage.get_semantic_model.side_effect = RuntimeError(
            "Table `orders` belongs to multiple semantic models"
        )

        result = tool.search_table("orders")

        assert result.success == 1
        assert result.result["metadata"][0]["description"] == "raw metadata description"


class TestExecuteDDLDatabaseParam:
    """Tests for execute_ddl with the database parameter for multi-connector routing."""

    def _make_tool(self, connector=None):
        if connector is None:
            connector = Mock()
            connector.dialect = "sqlite"
            connector.get_databases.return_value = []
            ddl_result = Mock()
            ddl_result.success = True
            connector.execute_ddl.return_value = ddl_result
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(connector)

    def test_execute_ddl_with_database_routes_to_connector(self):
        """execute_ddl(database='greenplum') should call _get_connector('greenplum')."""
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        ddl_result = Mock(success=True)
        mock_connector.execute_ddl.return_value = ddl_result

        tool = self._make_tool(mock_connector)
        with patch.object(tool, "_get_connector", return_value=mock_connector) as mock_get:
            tool.execute_ddl("CREATE TABLE t (id INT)", datasource="greenplum")
            mock_get.assert_called_once_with("greenplum", "")

    def test_execute_ddl_without_database_uses_default(self):
        """execute_ddl() without database should call _get_connector with empty string."""
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        ddl_result = Mock(success=True)
        mock_connector.execute_ddl.return_value = ddl_result

        tool = self._make_tool(mock_connector)
        with patch.object(tool, "_get_connector", return_value=mock_connector) as mock_get:
            tool.execute_ddl("CREATE TABLE t (id INT)")
            mock_get.assert_called_once_with("", "")

    def test_execute_ddl_returns_database_in_result(self):
        """Successful execute_ddl should include database name in result."""
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        ddl_result = Mock(success=True)
        mock_connector.execute_ddl.return_value = ddl_result

        tool = self._make_tool(mock_connector)
        result = tool.execute_ddl("CREATE TABLE t (id INT)", datasource="greenplum")
        assert result.success == 1
        assert "datasource" in result.result

    def test_execute_ddl_postgresql_dialect_does_not_fail_after_execution(self):
        """Config/adapter dialect is ``postgresql`` but sqlglot's dialect name
        is ``postgres``. A successful connector DDL must not be reported as
        failed while building the validation target."""
        mock_connector = Mock()
        mock_connector.dialect = "postgresql"
        mock_connector.database = "analytics"
        mock_connector.get_databases.return_value = []
        ddl_result = Mock(success=True)
        mock_connector.execute_ddl.return_value = ddl_result

        tool = self._make_tool(mock_connector)
        result = tool.execute_ddl("CREATE TABLE public.t (id INT)", datasource="superset")

        assert result.success == 1
        assert result.result["datasource"] == "superset"
        assert result.result["deliverable_target"]["schema"] == "public"
        assert result.result["deliverable_target"]["table"] == "t"


class TestGetConnectorRouting:
    """Tests for _get_connector routing in single vs multi connector mode.

    Verifies that single-connector mode ignores the database parameter
    (always returning the primary connector), while multi-connector mode
    correctly routes to different connectors by logical name.
    """

    def _make_single_mode_tool(self, connector):
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(connector)

    def test_single_connector_ignores_database_param(self):
        """In single-connector mode, _get_connector always returns the same connector."""
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []

        tool = self._make_single_mode_tool(mock_connector)

        conn_default = tool._get_connector()
        conn_named = tool._get_connector("greenplum")
        conn_other = tool._get_connector("starrocks")

        # All three should be the exact same object
        assert conn_default is conn_named
        assert conn_named is conn_other
        assert conn_default is mock_connector

    def test_quote_sql_identifier_uses_selected_connector(self):
        mock_connector = Mock()
        mock_connector.dialect = "bigquery"
        mock_connector.get_databases.return_value = []
        mock_connector.quote_identifier.return_value = "`example-analytics-12345`"

        tool = self._make_single_mode_tool(mock_connector)

        quoted = tool.quote_sql_identifier("example-analytics-12345", database="main")

        assert quoted == "`example-analytics-12345`"
        mock_connector.quote_identifier.assert_called_once_with("example-analytics-12345")

    def test_multi_connector_routes_by_database_name(self):
        """In multi-connector mode, _get_connector returns different connectors."""
        from datus.tools.db_tools.db_manager import DBManager

        mock_source = Mock()
        mock_source.dialect = "duckdb"
        mock_source.get_databases.return_value = []
        mock_target = Mock()
        mock_target.dialect = "greenplum"
        mock_target.get_databases.return_value = []

        mock_db_manager = Mock(spec=DBManager)
        mock_db_manager.get_conn.side_effect = lambda ns, db="": mock_target if ns == "greenplum" else mock_source
        mock_db_manager.first_conn.return_value = mock_source

        mock_config = _mock_agent_config()
        mock_config.active_model.return_value.model = "gpt-5.4"
        mock_config.current_datasource = "duckdb"
        # Must have >1 database so DBFuncTool enters true multi-connector mode
        mock_config.current_db_configs.return_value = {"duckdb": Mock(), "greenplum": Mock()}

        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(
                mock_db_manager,
                agent_config=mock_config,
                default_datasource="duckdb",
            )

        # Verify multi-connector mode is active
        assert tool._is_multi_connector is True

        conn_source = tool._get_connector("duckdb")
        conn_target = tool._get_connector("greenplum")

        assert conn_source is mock_source
        assert conn_target is mock_target
        assert conn_source is not conn_target

    def test_multi_connector_defaults_coordinate_database_to_physical_name(self):
        """When database is omitted, table coordinates should use the connector's physical database name, not the datasource."""
        from datus.tools.db_tools.db_manager import DBManager

        mock_source = Mock()
        mock_source.dialect = "duckdb"
        mock_source.database_name = "PHYSICAL_DB"
        mock_source.get_databases.return_value = []

        mock_db_manager = Mock(spec=DBManager)
        mock_db_manager.get_conn.return_value = mock_source
        mock_db_manager.first_conn.return_value = mock_source

        mock_config = _mock_agent_config()
        mock_config.active_model.return_value.model = "gpt-5.4"
        mock_config.current_datasource = "duckdb"
        mock_config.current_db_configs.return_value = {"duckdb": Mock(), "greenplum": Mock()}

        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(
                mock_db_manager,
                agent_config=mock_config,
                default_datasource="duckdb",
            )

        coordinate = tool._build_table_coordinate("orders")

        assert tool._is_multi_connector is True
        assert coordinate.database == "PHYSICAL_DB"

    def test_explicit_database_raises_when_not_configured(self):
        """When caller explicitly passes a database that doesn't exist, raise DatusException (no silent fallback)."""
        from datus.tools.db_tools.db_manager import DBManager

        mock_connector = Mock()
        mock_connector.dialect = "duckdb"
        mock_connector.get_databases.return_value = []

        def _get_conn(ns, db=""):
            if ns == "unknown_db":
                raise KeyError("not found")
            return mock_connector

        mock_db_manager = Mock(spec=DBManager)
        mock_db_manager.get_conn.side_effect = _get_conn
        mock_db_manager.first_conn.return_value = mock_connector

        mock_config = _mock_agent_config()
        mock_config.active_model.return_value.model = "gpt-5.4"
        mock_config.current_datasource = "default_db"
        mock_config.current_db_configs.return_value = {"default_db": Mock(), "other_db": Mock()}

        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(mock_db_manager, agent_config=mock_config, default_datasource="default_db")

        with pytest.raises(DatusException, match="not configured"):
            tool._get_connector("unknown_db")

    def test_default_datasource_fallback(self):
        """When using empty datasource, falls back to _default_datasource and looks up via db_manager."""
        from datus.tools.db_tools.db_manager import DBManager

        mock_connector = Mock()
        mock_connector.dialect = "duckdb"
        mock_connector.get_databases.return_value = []

        mock_db_manager = Mock(spec=DBManager)
        mock_db_manager.get_conn.return_value = mock_connector
        mock_db_manager.first_conn.return_value = mock_connector

        mock_config = _mock_agent_config()
        mock_config.active_model.return_value.model = "gpt-5.4"
        mock_config.current_datasource = "default_db"
        mock_config.current_db_configs.return_value = {"default_db": Mock(), "other_db": Mock()}

        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(mock_db_manager, agent_config=mock_config, default_datasource="default_db")

        # Empty string = use default datasource
        conn = tool._get_connector("")
        assert conn is mock_connector
        mock_db_manager.get_conn.assert_called_with("default_db", "")

    def test_default_database_routes_connector_by_database(self):
        """DBFuncTool(default_database=X) binds its connector via get_conn(datasource, X)."""
        from datus.tools.db_tools.db_manager import DBManager

        conn = Mock()
        conn.dialect = "postgresql"
        conn.get_databases.return_value = []

        mock_db_manager = Mock(spec=DBManager)
        mock_db_manager.get_conn.return_value = conn
        mock_db_manager.first_conn.return_value = conn

        mock_config = _mock_agent_config()
        mock_config.active_model.return_value.model = "gpt-5.4"
        mock_config.current_datasource = "pg"
        mock_config.current_db_configs.return_value = {"pg": Mock(), "other": Mock()}

        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(
                mock_db_manager, agent_config=mock_config, default_datasource="pg", default_database="target_db"
            )

        assert tool._default_database == "target_db"
        # Primary connector bound via get_conn(datasource, target_db).
        mock_db_manager.get_conn.assert_any_call("pg", "target_db")

    def test_list_databases_multi_connector_returns_real_databases(self):
        """In multi-connector mode, list_databases should query the connector for real databases."""
        from datus.tools.db_tools.db_manager import DBManager

        mock_source = Mock()
        mock_source.dialect = "duckdb"
        mock_source.get_databases.return_value = ["analytics", "staging"]

        mock_db_manager = Mock(spec=DBManager)
        mock_db_manager.first_conn.return_value = mock_source
        mock_db_manager.get_conn.return_value = mock_source

        mock_config = _mock_agent_config()
        mock_config.active_model.return_value.model = "gpt-5.4"
        mock_config.current_datasource = "source_db"
        # Not a glob datasource → list_databases asks the connector.
        mock_config.current_db_config.return_value.path_pattern = ""
        databases = {"source_db": Mock(), "other_db": Mock()}
        mock_config.current_db_configs.return_value = databases

        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(mock_db_manager, agent_config=mock_config, default_datasource=list(databases.keys())[0])
        assert tool._is_multi_connector is True

        result = tool.list_databases()

        assert result.success == 1
        assert result.result == ["analytics", "staging"]

    def test_list_databases_multi_connector_error(self):
        """In multi-connector mode, connector failure returns error result."""
        from datus.tools.db_tools.db_manager import DBManager

        # First get_conn (primary connector at construction) succeeds; the list-databases
        # call then fails, exercising the error path.
        _state = {"first": True}

        def _gc(ns, db=""):
            if _state["first"]:
                _state["first"] = False
                return Mock(dialect="duckdb", database_name="source_db", get_databases=Mock(return_value=[]))
            raise ConnectionError("adapter not installed")

        mock_db_manager = Mock(spec=DBManager)
        mock_db_manager.first_conn.return_value = Mock(dialect="duckdb")
        mock_db_manager.get_conn.side_effect = _gc

        mock_config = _mock_agent_config()
        mock_config.active_model.return_value.model = "gpt-5.4"
        mock_config.current_datasource = "source_db"
        mock_config.current_db_config.return_value.path_pattern = ""
        databases = {"source_db": Mock(), "broken_db": Mock()}
        mock_config.current_db_configs.return_value = databases

        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(mock_db_manager, agent_config=mock_config, default_datasource=list(databases.keys())[0])
        assert tool._is_multi_connector is True

        result = tool.list_databases()

        assert result.success == 0
        assert "adapter not installed" in result.error


class TestTransferQueryResult:
    """Tests for DBFuncTool.transfer_query_result method."""

    @pytest.fixture(autouse=True)
    def diagnostic_root(self, tmp_path, monkeypatch):
        monkeypatch.setattr(DBFuncTool, "_bulk_root", lambda self: tmp_path)

    def _make_multi_tool(self, source_connector, target_connector, default_db="source_db"):
        """Create a DBFuncTool with mocked _get_connector for multi-db routing."""
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(source_connector)

        def get_connector(datasource=None):
            if datasource == "target_db":
                return target_connector
            return source_connector

        tool._get_connector = Mock(side_effect=get_connector)
        tool._default_datasource = default_db
        tool._db_manager = Mock(spec=DBManager)
        tool._datasources = [default_db, "target_db"]
        tool._track_connector(source_connector, default_db)
        tool._track_connector(target_connector, "target_db")
        return tool

    def _make_source_connector(self, df):
        """Create a mock source connector that returns a pandas DataFrame."""

        connector = Mock(
            spec=["dialect", "execute_query", "execute_pandas", "supports_query_timeout_override"],
            dialect="duckdb",
            supports_query_timeout_override=False,
        )
        connector.execute_pandas.return_value = SimpleNamespace(success=True, sql_return=df)
        return connector

    def _make_target_connector(self):
        """Create a mock target connector with execute_insert support."""
        connector = Mock()
        connector.dialect = "postgresql"
        connector.get_databases.return_value = []

        # Mock DDL execution (for TRUNCATE)
        ddl_result = Mock(success=True)
        connector.execute_ddl.return_value = ddl_result

        # Mock execute_insert for batch INSERT
        insert_result = Mock(success=True, row_count=0)
        connector.execute_insert.return_value = insert_result
        return connector, connector.execute_insert

    def test_transfer_helpers_honor_new_adapter_dialects(self, monkeypatch):
        import pandas as pd

        from datus.tools.db_tools import connector_registry

        monkeypatch.setattr(
            connector_registry,
            "get_parser_dialect",
            lambda dialect: "postgres" if dialect == "hologres" else None,
            raising=False,
        )

        assert DBFuncTool._identifier_quote_char("doris") == "`"
        # TiDB is matched on the adapter's own dialect name, not the parser
        # dialect: falling through to double quotes would emit transfer DDL and
        # INSERTs that TiDB rejects under its default sql_mode.
        assert DBFuncTool._identifier_quote_char("tidb") == "`"
        assert DBFuncTool._quote_column_identifier("order", "tidb") == "`order`"
        assert DBFuncTool._infer_transfer_column_type(pd.Series([1.5]), "hologres") == "DOUBLE PRECISION"

    def test_transfer_replace_mode_success(self):
        import pandas as pd

        df = pd.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]})
        source = self._make_source_connector(df)
        target, cursor = self._make_target_connector()

        tool = self._make_multi_tool(source, target)
        result = tool.transfer_query_result(
            source_sql="SELECT * FROM users",
            source_datasource="source_db",
            target_table="tgt.users",
            target_datasource="target_db",
            mode="replace",
            batch_size=5000,
        )

        assert result.success == 1
        assert result.result["rows_transferred"] == 3
        assert result.result["mode"] == "replace"
        # TRUNCATE should be called in replace mode
        target.execute_ddl.assert_called_once()
        assert "TRUNCATE" in target.execute_ddl.call_args[0][0].upper()

    def test_transfer_replace_creates_missing_target_table(self):
        import pandas as pd

        df = pd.DataFrame({"id": [1, 2], "name": ["a", "b"], "is_open": [True, False]})
        source = self._make_source_connector(df)
        target, _ = self._make_target_connector()
        target.execute_ddl.side_effect = [
            Mock(success=False, error='relation "tgt.users" does not exist'),
            Mock(success=True),
        ]

        tool = self._make_multi_tool(source, target)
        result = tool.transfer_query_result(
            source_sql="SELECT id, name, is_open FROM users",
            source_datasource="source_db",
            target_table="tgt.users",
            target_datasource="target_db",
            mode="replace",
        )

        assert result.success == 1
        assert result.result["rows_transferred"] == 2
        assert result.result["target_table_created"] is True
        ddl_calls = [call.args[0] for call in target.execute_ddl.call_args_list]
        assert ddl_calls[0] == "TRUNCATE TABLE tgt.users"
        assert ddl_calls[1].startswith("CREATE TABLE tgt.users")
        assert '"id" BIGINT' in ddl_calls[1]
        assert '"name" TEXT' in ddl_calls[1]
        assert '"is_open" BOOLEAN' in ddl_calls[1]
        assert "INSERT INTO tgt.users" in target.execute_insert.call_args.args[0]

    def test_transfer_dispatches_registered_dialect_operations(self):
        import pandas as pd

        df = pd.DataFrame({"id": [1, 2], "is_open": [True, False]})
        source = self._make_source_connector(df)
        target, _ = self._make_target_connector()
        target.execute_ddl.side_effect = [
            Mock(success=False, error="ORA-00942: table or view does not exist"),
            Mock(success=True),
        ]

        target_operations = Mock()
        target_operations.quote_identifier.side_effect = lambda name: f'"{name.upper()}"'
        target_operations.infer_transfer_type.side_effect = lambda _series: "NUMBER"
        target_operations.write_dataframe.return_value = 2

        def resolve_operations(*, connector=None, dialect=""):
            del dialect
            return target_operations if connector is target else None

        tool = self._make_multi_tool(source, target)
        with patch("datus.tools.func_tool.database.get_dialect_operations", side_effect=resolve_operations):
            result = tool.transfer_query_result(
                source_sql="SELECT id, is_open FROM users",
                source_datasource="source_db",
                target_table="tgt.users",
                target_datasource="target_db",
                mode="replace",
                batch_size=100,
            )

        assert result.success == 1
        source.execute_pandas.assert_called_once_with("SELECT id, is_open FROM users")
        source.execute_query.assert_not_called()
        assert result.result["source_row_count"] == 2
        assert result.result["source_row_count_verified"] is True
        create_sql = target.execute_ddl.call_args_list[1].args[0]
        assert '"ID" NUMBER' in create_sql
        assert '"IS_OPEN" NUMBER' in create_sql
        target_operations.write_dataframe.assert_called_once()
        assert target_operations.write_dataframe.call_args.args[0] is target
        assert target_operations.write_dataframe.call_args.args[1] == "tgt.users"
        assert target_operations.write_dataframe.call_args.args[3] == 100
        target.execute_insert.assert_not_called()

    def test_transfer_replace_creates_missing_target_table_for_mysql_contraction(self):
        import pandas as pd

        df = pd.DataFrame({"id": [1], "name": ["a"]})
        source = self._make_source_connector(df)
        target, _ = self._make_target_connector()
        target.execute_ddl.side_effect = [
            Mock(success=False, error="Table 'tgt.users' doesn't exist"),
            Mock(success=True),
        ]

        tool = self._make_multi_tool(source, target)
        result = tool.transfer_query_result(
            source_sql="SELECT id, name FROM users",
            source_datasource="source_db",
            target_table="tgt.users",
            target_datasource="target_db",
            mode="replace",
        )

        assert result.success == 1
        assert result.result["target_table_created"] is True
        assert target.execute_ddl.call_args_list[1].args[0].startswith("CREATE TABLE tgt.users")

    def test_transfer_create_target_keeps_complex_values_text_compatible(self):
        import pandas as pd

        df = pd.DataFrame(
            {
                "payload": [{"a": 1}],
                "raw_bytes": [b"abc"],
            }
        )
        source = self._make_source_connector(df)
        target, _ = self._make_target_connector()
        target.execute_ddl.side_effect = [
            Mock(success=False, error='relation "tgt.events" does not exist'),
            Mock(success=True),
        ]

        tool = self._make_multi_tool(source, target)
        result = tool.transfer_query_result(
            source_sql="SELECT payload, raw_bytes FROM events",
            source_datasource="source_db",
            target_table="tgt.events",
            target_datasource="target_db",
            mode="replace",
        )

        assert result.success == 1
        create_sql = target.execute_ddl.call_args_list[1].args[0]
        assert '"payload" TEXT' in create_sql
        assert '"raw_bytes" TEXT' in create_sql
        assert "JSONB" not in create_sql
        assert "BYTEA" not in create_sql

    def test_duckdb_transfer_preserves_pandas_values_and_types(self):
        from datetime import date, datetime, time
        from decimal import Decimal

        import pandas as pd

        from datus.tools.db_tools.config import DuckDBConfig
        from datus.tools.db_tools.duckdb_connector import DuckdbConnector

        values = (Decimal("99.125"), date(2026, 1, 2), datetime(2026, 1, 2, 3, 4), time(3, 4))
        columns = ["amount", "day", "ts", "clock", "raw", "payload", "items", "all null"]
        frame = pd.DataFrame([(*values, b"abc", {"key": 7}, [1, 2], None)], columns=columns)
        target = DuckdbConnector(DuckDBConfig(db_path=":memory:"))
        try:
            tool = self._make_multi_tool(self._make_source_connector(frame), target)
            result = tool.transfer_query_result("SELECT * FROM users", "source_db", "orders", "target_db")

            assert result.success == 1, result.error
            assert result.result["rows_transferred"] == 1
            with target.exclusive_connection() as connection:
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
                    (*values, "b'abc'", "{'key': 7}", "[1, 2]", None)
                ]
        finally:
            target.close()

    def test_transfer_replace_creates_missing_target_for_empty_result(self):
        import pandas as pd

        df = pd.DataFrame(columns=["id", "name"])
        source = self._make_source_connector(df)
        target, _ = self._make_target_connector()
        target.execute_ddl.side_effect = [
            Mock(success=False, error="no such table: tgt.users"),
            Mock(success=True),
        ]

        tool = self._make_multi_tool(source, target)
        result = tool.transfer_query_result(
            source_sql="SELECT id, name FROM users WHERE 1 = 0",
            source_datasource="source_db",
            target_table="tgt.users",
            target_datasource="target_db",
            mode="replace",
        )

        assert result.success == 1
        assert result.result["rows_transferred"] == 0
        assert result.result["target_table_created"] is True
        assert "target_table_create_sql" not in result.result
        assert target.execute_ddl.call_args.args[0].startswith("CREATE TABLE tgt.users")
        target.execute_insert.assert_not_called()

    def test_transfer_append_mode_no_truncate(self):
        import pandas as pd

        df = pd.DataFrame({"id": [1, 2]})
        source = self._make_source_connector(df)
        target, cursor = self._make_target_connector()

        tool = self._make_multi_tool(source, target)
        result = tool.transfer_query_result(
            source_sql="SELECT * FROM users",
            source_datasource="source_db",
            target_table="tgt.users",
            target_datasource="target_db",
            mode="append",
        )

        assert result.success == 1
        assert result.result["rows_transferred"] == 2
        # TRUNCATE should NOT be called in append mode
        target.execute_ddl.assert_not_called()

    def test_transfer_empty_result_set(self):
        import pandas as pd

        df = pd.DataFrame(columns=["id", "name"])
        source = self._make_source_connector(df)
        target, cursor = self._make_target_connector()

        tool = self._make_multi_tool(source, target)
        result = tool.transfer_query_result(
            source_sql="SELECT * FROM empty_table",
            source_datasource="source_db",
            target_table="tgt.t",
            target_datasource="target_db",
            mode="replace",
        )

        assert result.success == 1
        assert result.result["rows_transferred"] == 0

    @pytest.mark.parametrize("mismatched_side", ["source", "target"])
    def test_fixed_transfer_refuses_datasource_aliases(self, mismatched_side):
        import pandas as pd

        connector = self._make_source_connector(pd.DataFrame({"id": [1]}))
        tool = DBFuncTool(connector, default_datasource="fixed")
        names = {"source": "fixed", "target": "fixed"}
        names[mismatched_side] = "different"

        result = tool.transfer_query_result("SELECT 1", names["source"], "orders", names["target"])

        assert result.success == 0
        assert f"another {mismatched_side} datasource" in result.error
        connector.execute_pandas.assert_not_called()
        connector.execute_query.assert_not_called()

    @pytest.mark.parametrize(
        "rewritten, reason",
        [
            (None, "blocked by policy"),
            ("SELECT id FROM hidden LIMIT 1", "outside scoped context"),
            ("SELECT id FROM users LIMIT 2", "changed query row limits"),
            ("SELECT id FROM users LIMIT 1 OFFSET 2", "changed query row limits"),
            ("DELETE FROM users", "read-only"),
        ],
    )
    def test_transfer_rejects_denied_or_invalid_policy_sql(self, rewritten, reason, monkeypatch):
        import pandas as pd

        from datus.tools.policy_runtime import PolicyRuntime

        source = self._make_source_connector(pd.DataFrame({"id": [1]}))
        target, insert = self._make_target_connector()
        tool = self._make_multi_tool(source, target)
        tool._tables_by_datasource = {"source_db": "users", "target_db": "orders"}
        hook = Mock(
            return_value=SimpleNamespace(allowed=rewritten is not None, sql=rewritten, reason="blocked by policy")
        )
        runtime = PolicyRuntime(None)
        runtime._runtimes = [("rewrite", SimpleNamespace(before_sql_read=hook))]
        monkeypatch.setattr("datus.tools.func_tool.bulk_query_tools.PolicyRuntime", lambda config: runtime)

        sql = "SELECT id FROM users LIMIT 1"
        result = tool.transfer_query_result(sql, "source_db", "orders", "target_db")

        assert result.success == 0
        assert result.result["stage"] == "validation"
        assert reason in result.error
        assert hook.call_args.kwargs["datasource"] == "source_db"
        source.execute_query.assert_not_called()
        source.execute_pandas.assert_not_called()
        target.execute_ddl.assert_not_called()
        insert.assert_not_called()

    def test_transfer_checks_destination_scope_on_target_connector(self):
        import pandas as pd

        source = self._make_source_connector(pd.DataFrame({"id": [1]}))
        target, insert = self._make_target_connector()
        tool = self._make_multi_tool(source, target)
        tool._tables_by_datasource = {"source_db": "users", "target_db": "orders"}

        result = tool.transfer_query_result("SELECT id FROM users", "source_db", "users", "target_db")

        assert result.success == 0
        assert "Target table is outside scoped context: users" in result.error
        source.execute_pandas.assert_not_called()
        target.execute_ddl.assert_not_called()
        insert.assert_not_called()

    @pytest.mark.parametrize("native_target", [False, True], ids=["legacy", "duckdb"])
    @pytest.mark.parametrize(
        "fail_at, expected_timeline",
        [
            (1, ["verify"]),
            (2, ["verify", "fetch", "verify"]),
            (3, ["verify", "fetch", "verify", "mask", "verify"]),
        ],
    )
    def test_transfer_verifies_bound_context_before_mutation(
        self, fail_at, expected_timeline, native_target, monkeypatch
    ):
        import pandas as pd
        import pyarrow as pa

        from datus.tools.db_tools.config import DuckDBConfig
        from datus.tools.db_tools.duckdb_connector import DuckdbConnector
        from datus.tools.policy_runtime import PolicyRuntime
        from datus.utils.exceptions import ErrorCode

        source = self._make_source_connector(pd.DataFrame({"id": [1]}))
        if native_target:
            target = DuckdbConnector(DuckDBConfig(db_path=":memory:"))
        else:
            target, insert = self._make_target_connector()
        tool = self._make_multi_tool(source, target)
        timeline = []

        if native_target:
            exclusive_connection = target.exclusive_connection

            def acquire_target():
                timeline.append("target_lock")
                return exclusive_connection()

            monkeypatch.setattr(target, "exclusive_connection", acquire_target)

        def fetch(*args, **kwargs):
            timeline.append("fetch")
            return SimpleNamespace(success=True, sql_return=pa.table({"id": [1]}))

        source.execute_query.side_effect = fetch

        def verify():
            timeline.append("verify")
            if timeline.count("verify") == fail_at:
                raise DatusException(ErrorCode.POLICY_DENIED, message="Source policy context changed")

        def mask(table, **kwargs):
            timeline.append("mask")
            return SimpleNamespace(allowed=True, result=table)

        bound = SimpleNamespace(target=None, rewrite_sql=lambda sql, target: sql, verify_context=verify)
        runtime = PolicyRuntime(None)
        runtime._runtimes = [("bound", SimpleNamespace(bind_read=lambda **kwargs: bound, after_read_result=mask))]
        monkeypatch.setattr("datus.tools.func_tool.bulk_query_tools.PolicyRuntime", lambda config: runtime)

        result = tool.transfer_query_result("SELECT id FROM users", "source_db", "orders", "target_db")

        assert result.success == 0
        assert result.result["stage"] == "source_read"
        assert result.result["error_code"] == ErrorCode.POLICY_DENIED.code
        assert timeline == expected_timeline
        assert source.execute_query.call_count == int(fail_at > 1)
        if native_target:
            target.close()
        else:
            target.execute_ddl.assert_not_called()
            insert.assert_not_called()

    @pytest.mark.parametrize("timeout", [True, "12", 1.5, 0, 901])
    def test_transfer_rejects_invalid_timeout_before_routing(self, timeout, monkeypatch):
        import pandas as pd

        monkeypatch.setenv("DATUS_SQL_TOOL_MAX_TIMEOUT_SECONDS", "900")
        source = self._make_source_connector(pd.DataFrame({"id": [1]}))
        target, _ = self._make_target_connector()
        tool = self._make_multi_tool(source, target)

        result = tool.transfer_query_result("SELECT 1", "source_db", "orders", "target_db", timeout=timeout)

        assert result.success == 0
        assert result.result["stage"] == "validation"
        assert "integer from 1 to 900" in result.error
        tool._get_connector.assert_not_called()

    @pytest.mark.parametrize(
        "supported, rewritten, reason",
        [
            (False, None, "does not support a per-query timeout"),
            (True, "SHOW TABLES", "requires a single source SELECT"),
        ],
    )
    def test_transfer_timeout_refuses_unsupported_sql_or_source(self, supported, rewritten, reason, monkeypatch):
        import pandas as pd

        from datus.tools.policy_runtime import PolicyRuntime

        source = self._make_source_connector(pd.DataFrame({"id": [1]}))
        source.supports_query_timeout_override = supported
        target, insert = self._make_target_connector()
        tool = self._make_multi_tool(source, target)
        runtime = PolicyRuntime(None)
        if rewritten:
            runtime._runtimes = [
                (
                    "rewrite",
                    SimpleNamespace(before_sql_read=lambda sql, **kw: SimpleNamespace(allowed=True, sql=rewritten)),
                )
            ]
        monkeypatch.setattr("datus.tools.func_tool.bulk_query_tools.PolicyRuntime", lambda config: runtime)

        result = tool.transfer_query_result("SELECT 1", "source_db", "orders", "target_db", timeout=12)

        assert result.success == 0
        assert result.result["stage"] == "validation"
        assert reason in result.error
        source.execute_pandas.assert_not_called()
        source.execute_query.assert_not_called()
        target.execute_ddl.assert_not_called()
        insert.assert_not_called()

    @pytest.mark.parametrize("timeout, policy", [(None, False), (900, False), (900, True)])
    def test_transfer_timeout_dispatches_once(self, timeout, policy, monkeypatch):
        import pandas as pd
        import pyarrow as pa

        from datus.tools.policy_runtime import PolicyRuntime

        monkeypatch.setenv("DATUS_SQL_TOOL_MAX_TIMEOUT_SECONDS", "900")
        frame = pd.DataFrame({"id": [1]})
        source = self._make_source_connector(frame)
        source.supports_query_timeout_override = True
        runtime = PolicyRuntime(None)
        if policy:
            runtime._runtimes = [
                (
                    "result",
                    SimpleNamespace(after_read_batch=lambda table, **kw: SimpleNamespace(allowed=True, result=table)),
                )
            ]
        monkeypatch.setattr("datus.tools.func_tool.bulk_query_tools.PolicyRuntime", lambda config: runtime)
        source.execute_query.return_value = SimpleNamespace(
            success=True, sql_return=pa.Table.from_pandas(frame) if policy else frame
        )
        target, insert = self._make_target_connector()
        tool = self._make_multi_tool(source, target)

        result = tool.transfer_query_result("SELECT 1", "source_db", "orders", "target_db", timeout=timeout)

        assert result.success == 1, result.error
        assert result.result["transferred_row_count"] == 1
        insert.assert_called_once()
        if timeout is None:
            source.execute_pandas.assert_called_once_with("SELECT 1")
            source.execute_query.assert_not_called()
        else:
            source.execute_query.assert_called_once_with(
                "SELECT 1", result_format="arrow" if policy else "pandas", query_timeout_seconds=900
            )
            source.execute_pandas.assert_not_called()

    @pytest.mark.parametrize("structured", [False, True])
    def test_source_timeout_leaves_target_untouched(self, structured):
        import pandas as pd

        source = self._make_source_connector(pd.DataFrame({"id": [1]}))
        source.supports_query_timeout_override = True
        error = "error_code=500002, error_message=Source query timed out"
        fields = {"error_code": "500099"} if structured else {}
        source.execute_query.return_value = SimpleNamespace(success=False, error=error, **fields)
        target, insert = self._make_target_connector()
        tool = self._make_multi_tool(source, target)

        result = tool.transfer_query_result("SELECT 1", "source_db", "orders", "target_db", timeout=12)

        assert result.success == 0
        assert result.result["stage"] == "source_read"
        assert result.result["error_code"] == ("500099" if structured else "500002")
        source.execute_query.assert_called_once_with("SELECT 1", result_format="pandas", query_timeout_seconds=12)
        source.execute_pandas.assert_not_called()
        target.execute_ddl.assert_not_called()
        insert.assert_not_called()

    @pytest.mark.parametrize("convertible", [False, True])
    def test_transfer_pandas_only_source_converts_once(self, convertible, monkeypatch):
        import pandas as pd

        from datus.tools.policy_runtime import PolicyRuntime

        frame = pd.DataFrame({"id": [1, 2] if convertible else [1, "mixed"]})
        source = self._make_source_connector(frame)
        del source.execute_query
        target, insert = self._make_target_connector()
        tool = self._make_multi_tool(source, target)
        hook = Mock(side_effect=lambda table, **kwargs: SimpleNamespace(allowed=True, result=table.slice(0, 1)))
        runtime = PolicyRuntime(None)
        runtime._runtimes = [("result", SimpleNamespace(after_read_result=hook))]
        monkeypatch.setattr("datus.tools.func_tool.bulk_query_tools.PolicyRuntime", lambda config: runtime)

        result = tool.transfer_query_result("SELECT id FROM users", "source_db", "orders", "target_db")

        source.execute_pandas.assert_called_once_with("SELECT id FROM users")
        if convertible:
            assert result.success == 1, result.error
            assert result.result["source_row_count"] == result.result["transferred_row_count"] == 1
            assert hook.call_args.args[0].to_pylist() == [{"id": 1}, {"id": 2}]
            insert.assert_called_once()
        else:
            assert result.success == 0
            assert result.result["stage"] == "source_read"
            assert result.result["error_code"] == "ArrowInvalid"
            hook.assert_not_called()
            target.execute_ddl.assert_not_called()
            insert.assert_not_called()

    def test_transfer_preserves_commit_error_code(self):
        import pandas as pd
        from datus_db_core.exceptions import DatusDbException
        from datus_db_core.exceptions import ErrorCode as DbErrorCode

        source = self._make_source_connector(pd.DataFrame({"id": [1]}))
        target, insert = self._make_target_connector()
        failure = DatusDbException(DbErrorCode.DB_CONNECTION_TIMEOUT)
        target.connection.commit.side_effect = failure
        tool = self._make_multi_tool(source, target)

        result = tool.transfer_query_result("SELECT 1", "source_db", "orders", "target_db", mode="append")

        assert result.success == 0
        assert result.result["stage"] == "commit"
        assert result.result["error_code"] == failure.code.code
        insert.assert_called_once()
        target.connection.commit.assert_called_once()

    def test_transfer_source_query_failure(self):
        source = Mock()
        source.dialect = "duckdb"
        source.get_databases.return_value = []
        exec_result = Mock(success=False, error="syntax error in SQL")
        source.execute_pandas.return_value = exec_result

        target, _ = self._make_target_connector()
        tool = self._make_multi_tool(source, target)

        result = tool.transfer_query_result(
            source_sql="SELECT bad syntax",
            source_datasource="source_db",
            target_table="tgt.t",
            target_datasource="target_db",
        )

        assert result.success == 0
        assert "syntax error" in result.error

    @pytest.mark.parametrize("after_policy", [False, True])
    def test_transfer_exceeds_row_limit(self, after_policy, monkeypatch):
        import pandas as pd
        import pyarrow as pa

        from datus.tools.policy_runtime import PolicyRuntime

        large = pa.table({"id": pa.array(range(1_000_001))})
        small = large.slice(0, 1)
        source = self._make_source_connector(pd.DataFrame({"id": [1]}))
        target, insert = self._make_target_connector()
        tool = self._make_multi_tool(source, target)
        source.execute_query.return_value = SimpleNamespace(success=True, sql_return=small if after_policy else large)
        hook = Mock(return_value=SimpleNamespace(allowed=True, result=large))
        runtime = PolicyRuntime(None)
        runtime._runtimes = [("result", SimpleNamespace(after_read_result=hook))]
        monkeypatch.setattr("datus.tools.func_tool.bulk_query_tools.PolicyRuntime", lambda config: runtime)

        result = tool.transfer_query_result("SELECT id FROM huge", "source_db", "tgt.t", "target_db")

        assert result.success == 0
        assert result.result["stage"] == "source_read"
        assert "1,000,000" in result.error
        assert hook.call_count == int(after_policy)
        source.execute_query.assert_called_once_with("SELECT id FROM huge", result_format="arrow")
        source.execute_pandas.assert_not_called()
        target.execute_ddl.assert_not_called()
        insert.assert_not_called()

    def test_transfer_invalid_mode(self):
        import pandas as pd

        df = pd.DataFrame({"id": [1]})
        source = self._make_source_connector(df)
        target, _ = self._make_target_connector()

        tool = self._make_multi_tool(source, target)
        result = tool.transfer_query_result(
            source_sql="SELECT 1",
            source_datasource="source_db",
            target_table="tgt.t",
            target_datasource="target_db",
            mode="upsert",
        )

        assert result.success == 0
        assert "mode" in result.error.lower()

    def test_transfer_uses_correct_connectors(self):
        import pandas as pd

        df = pd.DataFrame({"id": [1]})
        source = self._make_source_connector(df)
        target, cursor = self._make_target_connector()

        tool = self._make_multi_tool(source, target)
        tool.transfer_query_result(
            source_sql="SELECT * FROM t",
            source_datasource="source_db",
            target_table="tgt.t",
            target_datasource="target_db",
            mode="append",
        )

        # Verify _get_connector was called with both databases
        calls = [c[0][0] for c in tool._get_connector.call_args_list]
        assert "source_db" in calls
        assert "target_db" in calls

    def test_transfer_batch_partial_failure(self):
        import pandas as pd

        # Create a df that will need multiple batches
        df = pd.DataFrame({"id": range(10), "name": [f"n{i}" for i in range(10)]})
        source = self._make_source_connector(df)
        target, execute_insert = self._make_target_connector()

        # Make execute_insert fail on the second call
        execute_insert.side_effect = [Mock(success=True), RuntimeError("disk full")]

        tool = self._make_multi_tool(source, target)
        result = tool.transfer_query_result(
            source_sql="SELECT * FROM t",
            source_datasource="source_db",
            target_table="tgt.t",
            target_datasource="target_db",
            mode="append",
            batch_size=5,  # Force 2 batches
        )

        assert result.success == 0
        assert "disk full" in result.error

    def test_transfer_truncate_failure_in_replace_mode(self):
        """Replace mode should report error when TRUNCATE fails."""
        import pandas as pd

        df = pd.DataFrame({"id": [1]})
        source = self._make_source_connector(df)
        target, _ = self._make_target_connector()
        # Make TRUNCATE fail
        target.execute_ddl.return_value = Mock(success=False, error="permission denied")

        tool = self._make_multi_tool(source, target)
        result = tool.transfer_query_result(
            source_sql="SELECT 1",
            source_datasource="source_db",
            target_table="tgt.t",
            target_datasource="target_db",
            mode="replace",
        )

        assert result.success == 0
        assert "permission denied" in result.error

    def test_transfer_source_without_execute_pandas(self):
        """Source connector without execute_pandas should report clear error."""
        source = Mock(spec=["dialect", "get_databases"])
        source.dialect = "sqlite"
        source.get_databases.return_value = []
        target, _ = self._make_target_connector()

        tool = self._make_multi_tool(source, target)
        result = tool.transfer_query_result(
            source_sql="SELECT 1",
            source_datasource="source_db",
            target_table="tgt.t",
            target_datasource="target_db",
        )

        assert result.success == 0
        assert "pandas" in result.error.lower()

    def test_transfer_batch_size_zero(self):
        """batch_size <= 0 should be rejected."""
        import pandas as pd

        df = pd.DataFrame({"id": [1]})
        source = self._make_source_connector(df)
        target, _ = self._make_target_connector()

        tool = self._make_multi_tool(source, target)
        result = tool.transfer_query_result(
            source_sql="SELECT 1",
            source_datasource="source_db",
            target_table="tgt.t",
            target_datasource="target_db",
            batch_size=0,
        )

        assert result.success == 0
        assert "batch_size" in result.error

    def test_transfer_invalid_target_table(self):
        """SQL-injection-style target_table should be rejected."""
        import pandas as pd

        df = pd.DataFrame({"id": [1]})
        source = self._make_source_connector(df)
        target, _ = self._make_target_connector()

        tool = self._make_multi_tool(source, target)

        for bad_name in ["users; DROP TABLE x", "123bad", "table name with spaces"]:
            result = tool.transfer_query_result(
                source_sql="SELECT 1",
                source_datasource="source_db",
                target_table=bad_name,
                target_datasource="target_db",
            )
            assert result.success == 0, f"Expected rejection for target_table='{bad_name}'"
            assert f"Invalid target_table identifier: '{bad_name}'" in result.error

    def test_transfer_target_connector_raises_returns_error(self):
        """When _get_connector raises for target_datasource, should return success=0."""
        source = Mock()
        source.dialect = "duckdb"
        source.get_databases.return_value = []

        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(source)

        def get_connector(datasource=None):
            if datasource == "target_db":
                raise ConnectionError("target adapter not installed")
            return source

        tool._get_connector = Mock(side_effect=get_connector)
        tool._default_datasource = "source_db"
        tool._track_connector(source, "source_db")

        result = tool.transfer_query_result(
            source_sql="SELECT 1",
            source_datasource="source_db",
            target_table="tgt.t",
            target_datasource="target_db",
        )

        assert result.success == 0
        assert "target" in result.error.lower()

    @pytest.mark.parametrize("batch_size", [True, 1.5, 10_001])
    def test_transfer_rejects_oversized_or_noninteger_batches_before_execution(self, batch_size):
        import pandas as pd

        source = self._make_source_connector(pd.DataFrame({"id": [1]}))
        target, insert = self._make_target_connector()
        tool = self._make_multi_tool(source, target)
        result = tool.transfer_query_result(
            "SELECT id FROM users", "source_db", "orders", "target_db", batch_size=batch_size
        )
        assert result.success == 0
        assert "batch_size" in result.error
        source.execute_pandas.assert_not_called()
        target.execute_ddl.assert_not_called()
        insert.assert_not_called()

    def test_transfer_checks_all_insert_byte_limits_before_replace(self):
        import pandas as pd

        source = self._make_source_connector(pd.DataFrame({"payload": ["ok", "数据'" * 10]}))
        target, insert = self._make_target_connector()
        tool = self._make_multi_tool(source, target)
        tool._TRANSFER_MAX_SQL_BYTES = 100
        result = tool.transfer_query_result(
            "SELECT payload FROM users", "source_db", "orders", "target_db", batch_size=1
        )
        assert result.success == 0
        assert "SQL limit" in result.error
        source.execute_pandas.assert_called_once()
        target.execute_ddl.assert_not_called()
        insert.assert_not_called()

    def test_native_transfer_checks_oversized_identifiers_before_replace(self):
        import pandas as pd

        source = self._make_source_connector(pd.DataFrame({"a" * (1024 * 1024 + 1): [1]}))
        target, insert = self._make_target_connector()
        operations = Mock()
        operations.quote_identifier.side_effect = lambda name: '"' + name.upper().replace('"', '""') + '"'
        tool = self._make_multi_tool(source, target)
        with patch(
            "datus.tools.func_tool.database.get_dialect_operations",
            side_effect=lambda **kwargs: operations if kwargs.get("connector") is target else None,
        ):
            result = tool.transfer_query_result("SELECT value FROM users", "source_db", "orders", "target_db")
        assert result.success == 0
        assert "SQL limit" in result.error
        source.execute_pandas.assert_called_once()
        target.execute_ddl.assert_not_called()
        operations.write_dataframe.assert_not_called()
        insert.assert_not_called()

    def test_native_empty_replace_keeps_existing_clear_behavior_without_an_insert(self):
        import pandas as pd

        source = self._make_source_connector(pd.DataFrame(columns=["a" * (1024 * 1024 + 1)]))
        target, _ = self._make_target_connector()
        operations = Mock()
        tool = self._make_multi_tool(source, target)
        with patch(
            "datus.tools.func_tool.database.get_dialect_operations",
            side_effect=lambda **kwargs: operations if kwargs.get("connector") is target else None,
        ):
            result = tool.transfer_query_result("SELECT value FROM users", "source_db", "orders", "target_db")
        assert result.success == 1, result.error
        assert result.result["rows_transferred"] == 0
        target.execute_ddl.assert_called_once_with("TRUNCATE TABLE orders")
        operations.write_dataframe.assert_not_called()

    @pytest.mark.parametrize("sql_limit,allowed", [(54, True), (53, False)])
    def test_native_transfer_checks_bind_sql_size_without_counting_bound_values(self, sql_limit, allowed):
        import pandas as pd

        payload = "x" * (1024 * 1024 + 1)
        source = self._make_source_connector(pd.DataFrame({"id": [1], "payload": [payload]}))
        target, _ = self._make_target_connector()
        operations = Mock()
        operations.quote_identifier.side_effect = lambda name: f'"{name.upper()}"'
        operations.write_dataframe.return_value = 1
        tool = self._make_multi_tool(source, target)
        tool._TRANSFER_MAX_SQL_BYTES = sql_limit
        with patch(
            "datus.tools.func_tool.database.get_dialect_operations",
            side_effect=lambda **kwargs: operations if kwargs.get("connector") is target else None,
        ):
            result = tool.transfer_query_result("SELECT id, payload FROM users", "source_db", "orders", "target_db")
        if allowed:
            assert result.success == 1, result.error
            target.execute_ddl.assert_called_once_with("TRUNCATE TABLE orders")
            operations.write_dataframe.assert_called_once()
            assert operations.write_dataframe.call_args.args[2]["payload"].tolist() == [payload]
        else:
            assert result.success == 0
            assert "SQL limit" in result.error
            target.execute_ddl.assert_not_called()
            operations.write_dataframe.assert_not_called()

    def test_transfer_never_echoes_large_source_sql(self):
        import hashlib
        import json

        import pandas as pd

        source = self._make_source_connector(pd.DataFrame({"id": [1]}))
        target, _ = self._make_target_connector()
        tool = self._make_multi_tool(source, target)
        sql = "SELECT id FROM users /*" + "sensitive query data " * 10_000 + "*/"
        result = tool.transfer_query_result(sql, "source_db", "orders", "target_db")
        assert result.success == 1, result.error
        assert result.result["rows_transferred"] == 1
        assert result.result["source_sql_sha256"] == hashlib.sha256(sql.encode()).hexdigest()
        assert "source_sql" not in result.result
        assert "target_table_create_sql" not in result.result
        assert len(json.dumps(result.model_dump()).encode()) <= 16_384
        source.execute_pandas.assert_called_once_with(sql)

    @pytest.mark.parametrize("phase", ["source", "insert_result", "insert_exception"])
    def test_transfer_large_database_errors_stay_out_of_tool_results(self, tmp_path, phase):
        import gzip
        import json

        import pandas as pd

        source = self._make_source_connector(pd.DataFrame({"id": range(4)}))
        target, insert = self._make_target_connector()
        tool = self._make_multi_tool(source, target)
        payload = "private row 数据" * 300_000
        error = "database failure [SQL: INSERT INTO orders VALUES ('" + payload + "')]"
        if phase == "source":
            source.execute_pandas.return_value = Mock(success=False, error=error)
        else:
            failure = RuntimeError(error) if phase == "insert_exception" else Mock(success=False, error=error)
            insert.side_effect = [Mock(success=True), failure]
        result = tool.transfer_query_result("SELECT id FROM users", "source_db", "orders", "target_db", batch_size=2)
        assert result.success == 0
        assert "database failure" in result.error
        wire = json.dumps(result.model_dump(), ensure_ascii=False).encode()
        assert len(result.error.encode()) <= 2048
        assert len(wire) <= 16_384
        assert b"private row" not in wire
        with gzip.open(tmp_path / result.result["diagnostic_ref"], "rt") as diagnostic:
            assert payload in diagnostic.read()
        expected_stage = "source_read" if phase == "source" else "target_write"
        assert result.result["stage"] == expected_stage
        expected_code = {
            "source": "SOURCE_READ_FAILED",
            "insert_result": "TARGET_WRITE_FAILED",
            "insert_exception": "RuntimeError",
        }
        assert result.result["error_code"] == expected_code[phase]
        if phase == "source":
            target.execute_ddl.assert_not_called()
            insert.assert_not_called()
        else:
            assert "after writing 2 rows" in result.error
            assert insert.call_count == 2


class TestPathTraversalGuard:
    """Tests for _read_sql_from_file path traversal prevention."""

    def _make_tool(self):
        connector = Mock()
        connector.dialect = "sqlite"
        connector.get_databases.return_value = []
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(connector)

    def test_rejects_absolute_path(self):
        """Absolute paths must be rejected to prevent sandbox escape."""
        from datus.utils.exceptions import DatusException

        tool = self._make_tool()
        with pytest.raises(DatusException):
            tool._read_sql_from_file("/etc/passwd")

    def test_rejects_dotdot_traversal(self):
        """Paths with .. must be rejected."""
        from datus.utils.exceptions import DatusException

        tool = self._make_tool()
        with pytest.raises(DatusException):
            tool._read_sql_from_file("../../../etc/passwd")

    def test_execute_write_rejects_absolute_sql_file(self):
        """execute_write must reject absolute .sql file paths."""
        tool = self._make_tool()
        result = tool.execute_write("/etc/passwd.sql")
        assert result.success == 0
        assert "failed" in result.error.lower()


class TestDBFuncToolExecuteSql:
    """Tests for the unified ``execute_sql`` dispatch entry point."""

    def _make_tool(self, connector=None, agent_config=None):
        if connector is None:
            connector = Mock()
            connector.dialect = "sqlite"
            connector.get_databases.return_value = []
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(connector, agent_config=agent_config, default_datasource="warehouse")

    @pytest.mark.asyncio
    async def test_registered_sql_passes_the_override_to_the_selected_connector(self, monkeypatch):
        import asyncio
        from types import SimpleNamespace

        from datus.schemas.node_models import ExecuteSQLResult

        monkeypatch.setenv("DATUS_SQL_TOOL_MAX_TIMEOUT_SECONDS", "900")
        connector = Mock(dialect="sqlite", supports_query_timeout_override=True)
        connector.get_databases.return_value = []
        connector.execute_query.return_value = ExecuteSQLResult(success=True, sql_return=[{"n": 1}])
        db = self._make_tool(connector)
        tool = db.to_function_tool(db.execute_sql)
        compress = Mock(wraps=db.compressor.compress)
        monkeypatch.setattr(db.compressor, "compress", compress)
        context = SimpleNamespace()
        assert "1 to 900" in tool.params_json_schema["properties"]["timeout"]["description"]

        sql = "SELECT 1 AS n"
        result = await tool.on_invoke_tool(context, json.dumps({"sql": sql, "timeout": 600}))
        assert result["success"] == 1, result
        assert json.loads(context.tool_arguments)["timeout"] == 600
        connector.execute_query.assert_called_once_with(sql, result_format="list", query_timeout_seconds=600)
        compress.assert_called_once_with([{"n": 1}], row_threshold=50, token_threshold=3584)

        connector.execute_query.reset_mock()
        results = await asyncio.gather(
            tool.on_invoke_tool(None, json.dumps({"sql": "SELECT 2 AS n", "timeout": 7})),
            tool.on_invoke_tool(None, json.dumps({"sql": sql, "timeout": None})),
        )
        assert [result["success"] for result in results] == [1, 1], results
        connector.execute_query.assert_any_call("SELECT 2 AS n", result_format="list", query_timeout_seconds=7)
        connector.execute_query.assert_any_call(sql, result_format="list")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error_code, connector_error, expect_timeout_guidance",
        [
            ("500002", "read timeout", True),
            (None, "error_code=500002, error_message=Connection to database timed out: read timeout", True),
            (None, "error_code=500006, error_message=Unknown column", False),
        ],
    )
    async def test_registered_sql_explains_connection_timeout_recovery(
        self, error_code, connector_error, expect_timeout_guidance
    ):
        from datus.schemas.node_models import ExecuteSQLResult

        connector = Mock(dialect="sqlite", supports_query_timeout_override=False)
        connector.get_databases.return_value = []
        connector.execute_query.return_value = ExecuteSQLResult(
            success=False, error=connector_error, error_code=error_code
        )
        db = self._make_tool(connector)
        tool = db.to_function_tool(db.execute_sql)
        sql = "SELECT 1"

        result = await tool.on_invoke_tool(None, json.dumps({"sql": sql}))

        assert result["success"] == 0
        assert result["result"] is None
        assert result["error"].startswith(connector_error)
        assert ("resubmitting the same SQL" in result["error"]) is expect_timeout_guidance
        assert ("result is unverified" in result["error"]) is expect_timeout_guidance
        connector.execute_query.assert_called_once_with(sql, result_format="list")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "override, seconds, guidance",
        [
            (None, 2, "Do not retry write statements without checking their outcome."),
            (1, 1, "Check its outcome before retrying the query."),
        ],
    )
    async def test_registered_sql_normalizes_a_connector_timeout_before_the_outer_timer(
        self, monkeypatch, override, seconds, guidance
    ):
        import time

        from datus.schemas.node_models import ExecuteSQLResult

        monkeypatch.setattr("datus.tools.func_tool.database.SQL_TOOL_TIMEOUT_SECONDS", 2)
        monkeypatch.setenv("DATUS_SQL_TOOL_MAX_TIMEOUT_SECONDS", "300")
        connector = Mock(dialect="sqlite", supports_query_timeout_override=True, supports_read_query_timeout=True)
        connector.get_databases.return_value = []
        connector.execute_query.return_value = ExecuteSQLResult(success=False, error="interrupted", error_code="500007")
        db = self._make_tool(connector)
        tool = db.to_function_tool(db.execute_sql)
        context = SimpleNamespace()
        sql = "SELECT 1"
        before = time.monotonic()
        result = await tool.on_invoke_tool(context, json.dumps({"sql": sql, "timeout": override}))
        after = time.monotonic()

        assert result["success"] == 0
        assert result["result"] is None
        assert result["error"] == (
            f"SQL tool timed out after {seconds:g} seconds. Database execution may still be running. {guidance}"
        )
        assert context._datus_tool_status == "timeout"
        options = connector.execute_query.call_args.kwargs.copy()
        assert before + seconds <= options.pop("query_deadline_monotonic") <= after + seconds
        assert options == (
            {"result_format": "list"}
            if override is None
            else {"result_format": "list", "query_timeout_seconds": override}
        )
        assert connector.execute_query.call_args.args == (sql,)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "sql, timeout, supported, reason",
        [
            ("SELECT 1", 301, True, "1 to 300"),
            ("SELECT 1", 0, True, "1 to 300"),
            ("SELECT 1", True, True, "1 to 300"),
            ("SELECT 1", 1.5, True, "1 to 300"),
            ("SELECT 1", "1", True, "1 to 300"),
            ("SELECT 1", 1, False, "does not support"),
            ("SELECT 1", None, False, "Unknown parameter"),
            ("DELETE FROM example", 1, True, "only available for SELECT"),
        ],
    )
    async def test_registered_sql_rejects_invalid_or_unsupported_overrides(
        self, monkeypatch, sql, timeout, supported, reason
    ):
        if supported:
            monkeypatch.delenv("DATUS_SQL_TOOL_MAX_TIMEOUT_SECONDS", raising=False)
        else:
            monkeypatch.setenv("DATUS_SQL_TOOL_MAX_TIMEOUT_SECONDS", "invalid")
        connector = Mock(dialect="sqlite", supports_query_timeout_override=supported)
        connector.get_databases.return_value = []
        db = self._make_tool(connector)
        tool = db.to_function_tool(db.execute_sql)
        assert ("timeout" in tool.params_json_schema["properties"]) == supported
        result = await tool.on_invoke_tool(None, json.dumps({"sql": sql, "timeout": timeout}))
        assert result["success"] == 0 and reason in result["error"]
        connector.execute_query.assert_not_called()
        connector.execute.assert_not_called()

    @pytest.mark.parametrize(
        "dialect, extra, supported",
        [
            ("dws", {}, False),
            ("postgresql", {}, True),
            ("postgres", {}, True),
            ("postgresql", {"aurora": True}, False),
            ("hive", {}, True),
            ("hive", {"server_type": None}, True),
            ("hive", {"server_type": "inceptor"}, False),
        ],
    )
    def test_registered_sql_timeout_respects_secondary_datasource_dialect(self, monkeypatch, dialect, extra, supported):
        """A connector's inherited capability property does not establish support for its dialect."""
        from datus_db_core import AdapterMetadata, connector_registry

        class ConfigurableConnector:
            @property
            def supports_query_timeout_override(self):
                return True

        config = _mock_agent_config(current_datasource="primary")
        config.current_db_configs.return_value = {
            "primary": DbConfig(type="hologres"),
            "secondary": DbConfig(type=dialect, extra=extra),
        }
        manager = Mock(spec=DBManager)
        manager.get_conn.return_value = Mock(dialect="hologres", supports_query_timeout_override=False)
        registered_dialect = "postgresql" if dialect == "postgres" else dialect
        metadata = AdapterMetadata(registered_dialect, ConfigurableConnector)
        monkeypatch.setattr(
            connector_registry, "get_metadata", lambda db_type: metadata if db_type == dialect else None
        )

        db = self._make_tool(manager, agent_config=config)
        try:
            tool = db.to_function_tool(db.execute_sql)
            assert ("timeout" in tool.params_json_schema["properties"]) == supported
        finally:
            db.close()

    def test_registered_sql_timeout_handles_missing_and_dict_secondary_configs(self, monkeypatch):
        from datus_db_core import AdapterMetadata, connector_registry

        class ConfigurableConnector:
            @property
            def supports_query_timeout_override(self):
                return True

        config = _mock_agent_config(current_datasource="primary")
        config.current_db_configs.return_value = {
            "primary": DbConfig(type="hologres"),
            "secondary": {"type": "hive", "extra": {"server_type": None}},
        }
        manager = Mock(spec=DBManager)
        manager.get_conn.return_value = Mock(dialect="hologres", supports_query_timeout_override=False)
        metadata = AdapterMetadata("hive", ConfigurableConnector)
        monkeypatch.setattr(connector_registry, "get_metadata", lambda db_type: metadata if db_type == "hive" else None)

        db = self._make_tool(manager, agent_config=config)
        try:
            db._datasources = ["primary", "removed", "secondary"]
            tool = db.to_function_tool(db.execute_sql)
            assert "timeout" in tool.params_json_schema["properties"]

            config.current_db_configs.return_value = {"primary": DbConfig(type="hologres")}
            tool_without_secondary = db.to_function_tool(db.execute_sql)
            assert "timeout" not in tool_without_secondary.params_json_schema["properties"]
        finally:
            db.close()

    @pytest.mark.asyncio
    async def test_readonly_schema_tracks_instance_policy_without_changing_write_instances(self):
        from datus.tools.func_tool.base import FuncToolResult

        tool = self._make_tool()
        writable = tool.to_function_tool(tool.execute_sql)
        assert {"min_rows", "max_rows"} <= writable.params_json_schema["properties"].keys()
        assert "INSERT" in writable.description
        tool._read_only = True
        readonly = tool.to_function_tool(tool.execute_sql)
        assert not {"min_rows", "max_rows"} & readonly.params_json_schema["properties"].keys()
        assert "INSERT" not in readonly.description and "read-only" in readonly.description
        for description in (writable.description, readonly.description):
            description = " ".join(description.lower().split())
            assert "compressed query rows" in description
            assert "when available, prefer `list_tables` or `describe_table`" in description
            assert "table lists and full column metadata over metadata sql or system catalogs" in description
        tool.read_query = Mock(return_value=FuncToolResult(result=[{"n": 1}]))
        rejected = await readonly.on_invoke_tool(None, '{"sql":"SELECT 1", "max_rows":10}')
        assert rejected["success"] == 0
        tool.read_query.assert_not_called()
        result = await readonly.on_invoke_tool(None, '{"sql":"SELECT 1"}')
        assert result["success"] == 1
        assert {"min_rows", "max_rows"} <= writable.params_json_schema["properties"].keys()

    def test_select_routes_to_read_query(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        mock_connector.execute_query.return_value = Mock(success=True, sql_return=[{"a": 1}])

        tool = self._make_tool(mock_connector)
        tool.compressor.compress = Mock(return_value={"original_rows": 1, "compressed_data": "a\n1"})

        result = tool.execute_sql("SELECT * FROM users")

        assert result.success == 1
        mock_connector.execute_query.assert_called_once()
        tool.compressor.compress.assert_called_once_with([{"a": 1}], row_threshold=50, token_threshold=3584)
        # Read results are the compressor payload (carries compressed_data).
        assert result.result == {"original_rows": 1, "compressed_data": "a\n1"}

    @pytest.mark.parametrize("row_count", [35, 55])
    def test_execute_sql_previews_real_sqlite_rows(self, row_count):
        import csv
        from io import StringIO

        from datus.tools.db_tools.config import SQLiteConfig
        from datus.tools.db_tools.sqlite_connector import SQLiteConnector

        connector = SQLiteConnector(SQLiteConfig(db_path=":memory:"))
        sql = (
            "WITH RECURSIVE seq(n) AS (SELECT 1 UNION ALL "
            f"SELECT n + 1 FROM seq WHERE n < {row_count}) SELECT n FROM seq ORDER BY n"
        )
        all_values = list(range(1, row_count + 1))
        try:
            tool = self._make_tool(connector)
            result = tool.execute_sql(sql)
            assert result.success == 1, result.error
            assert result.result["original_rows"] == row_count
            assert result.row_count == row_count
            assert result.query_id != tool.execute_sql(sql).query_id
            rows = list(csv.DictReader(StringIO(result.result["compressed_data"])))
            if row_count == 35:
                assert result.result["compression_type"] == "none"
                assert [int(row["n"]) for row in rows] == all_values
            else:
                assert result.result["compression_type"] == "rows"
                assert [row["n"] for row in rows] == (
                    [str(n) for n in all_values[:10]] + ["..."] + [str(n) for n in all_values[-10:]]
                )

            raw = tool.read_query(sql, compress=False, preview_row_threshold=50, preview_token_threshold=2048)
            assert raw.success == 1, raw.error
            assert raw.result == [{"n": n} for n in all_values]
        finally:
            connector.close()

    def test_insert_routes_to_execute_write(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        mock_connector.execute_insert.return_value = Mock(success=True, row_count=2)

        tool = self._make_tool(mock_connector)
        result = tool.execute_sql("INSERT INTO users VALUES (1), (2)")

        assert result.success == 1
        assert result.result["sql_type"] == "insert"
        assert result.result["row_count"] == 2
        mock_connector.execute_insert.assert_called_once()

    def test_create_table_routes_to_execute_ddl(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        mock_connector.execute_ddl.return_value = Mock(success=True)

        tool = self._make_tool(mock_connector)
        result = tool.execute_sql("CREATE TABLE test (id INT)")

        assert result.success == 1
        assert result.result["message"] == "DDL executed successfully"
        mock_connector.execute_ddl.assert_called_once()

    def test_read_only_allows_select(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        mock_connector.execute_query.return_value = Mock(success=True, sql_return=[{"a": 1}])

        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(mock_connector, read_only=True)
        tool.compressor.compress = Mock(return_value={"original_rows": 1, "compressed_data": "a\n1"})

        result = tool.execute_sql("SELECT * FROM users")

        assert result.success == 1
        mock_connector.execute_query.assert_called_once()

    @pytest.mark.parametrize(
        "sql",
        [
            "INSERT INTO users VALUES (1)",
            "UPDATE users SET a = 1",
            "DELETE FROM users",
            "CREATE TABLE t (id INT)",
            "DROP TABLE users",
            "TRUNCATE TABLE users",
        ],
    )
    def test_read_only_rejects_non_read(self, sql):
        """A read-only DBFuncTool hard-rejects every non-read statement at the
        tool layer, independent of PermissionHooks."""
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []

        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(mock_connector, read_only=True)

        result = tool.execute_sql(sql)

        assert result.success == 0
        assert "read-only" in (result.error or "")
        mock_connector.execute_insert.assert_not_called()
        mock_connector.execute_ddl.assert_not_called()

    # ------------------------------------------------------------------ #
    # Deployment-wide ``agent.sql_read_only``                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _build(connector, **kwargs):
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(connector, **kwargs)

    @staticmethod
    def _connector():
        connector = Mock()
        connector.dialect = "sqlite"
        connector.get_databases.return_value = []
        connector.execute_insert.return_value = Mock(success=True, row_count=1)
        return connector

    def test_config_read_only_rejects_writes_when_caller_did_not_ask(self):
        """The deployment switch must reach callers that never pass read_only —
        which is 19 of the 24 DBFuncTool construction sites, plus the MCP server.
        """
        connector = self._connector()
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=True))

        result = tool.execute_sql("INSERT INTO users VALUES (1)")

        assert result.success == 0
        assert "read-only" in (result.error or "")
        connector.execute_insert.assert_not_called()

    def test_config_read_only_still_allows_select(self):
        connector = self._connector()
        connector.execute_query.return_value = Mock(success=True, sql_return=[{"a": 1}])
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=True))
        tool.compressor.compress = Mock(return_value={"original_rows": 1, "compressed_data": "a\n1"})

        assert tool.execute_sql("SELECT * FROM users").success == 1

    def test_instance_flag_wins_when_config_is_writable(self):
        """OR semantics, direction 1: the config may not relax a caller that
        already asked for read-only (Explore, ask_report, the validator copy).
        """
        connector = self._connector()
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=False), read_only=True)

        assert tool.read_only is True
        assert tool.execute_sql("INSERT INTO users VALUES (1)").success == 0
        connector.execute_insert.assert_not_called()

    def test_config_flag_wins_when_instance_is_writable(self):
        """OR semantics, direction 2."""
        connector = self._connector()
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=True), read_only=False)

        assert tool.read_only is True

    def test_no_agent_config_is_not_read_only(self):
        connector = self._connector()
        tool = self._build(connector)

        assert tool.read_only is False
        assert tool.execute_sql("INSERT INTO users VALUES (1)").success == 1

    def test_config_without_the_attribute_is_not_read_only(self):
        """Old / duck-typed config objects predating the switch must not break."""

        class LegacyConfig:
            def active_model(self):
                return Mock(model="gpt-4")

        connector = self._connector()
        tool = self._build(connector, agent_config=LegacyConfig())

        assert tool.read_only is False

    def test_string_false_is_not_read_only(self):
        """Proves ``_coerce_bool``, not ``bool()``: ``bool("false")`` is True and
        would wedge a duck-typed config into permanent read-only.
        """
        connector = self._connector()
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only="false"))

        assert tool.read_only is False

    def test_config_hardened_after_construction_is_honoured(self):
        """The API hands nodes a per-request config clone, so the flag is
        resolved per access rather than snapshotted in __init__.
        """
        connector = self._connector()
        config = _mock_agent_config(sql_read_only=False)
        tool = self._build(connector, agent_config=config)
        assert tool.read_only is False

        config.sql_read_only = True

        assert tool.read_only is True
        assert tool.execute_sql("INSERT INTO users VALUES (1)").success == 0

    def test_refusal_is_logged_with_its_source(self, caplog):
        """A refusal is the event an operator wants to see -- on a deployment
        running third-party content it means that content just tried to write.
        Successful reads are already logged in read_query, so a silent refusal
        would record the benign path and drop the notable one.
        """
        import logging

        connector = self._connector()
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=True))

        with caplog.at_level(logging.WARNING):
            tool.execute_sql("INSERT INTO users VALUES (1)")

        assert "rejected by read-only policy" in caplog.text
        # `source` separates a hardened deployment from a read-only agent doing
        # its job -- "investigate this" vs "working as intended".
        assert "deployment" in caplog.text

    def test_refusal_log_attributes_agent_read_only_separately(self, caplog):
        import logging

        connector = self._connector()
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=False), read_only=True)

        with caplog.at_level(logging.WARNING):
            tool.execute_sql("INSERT INTO users VALUES (1)")

        assert "rejected by read-only policy" in caplog.text
        assert "agent" in caplog.text

    def test_ddl_refusal_logs_the_specific_keyword(self, caplog):
        """`ddl` alone cannot tell an operator whether third-party content tried
        to CREATE a table or DROP one, and those warrant different responses.
        """
        import logging

        connector = self._connector()
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=True))

        with caplog.at_level(logging.WARNING):
            tool.execute_sql("DROP TABLE users")
        assert logged_fields(caplog.text)["sql_type"] == "drop"

        caplog.clear()
        with caplog.at_level(logging.WARNING):
            tool.execute_sql("CREATE TABLE t (id INT)")
        assert logged_fields(caplog.text)["sql_type"] == "create"

    def test_multi_statement_refusal_is_logged(self, caplog):
        """The sneakiest input in the set must not be the one with no audit
        trail. ``parse_sql_type`` reads only the first statement, so this
        arrives as a SELECT and is refused by the multi-statement rule rather
        than by the read-only gate -- a different code path, which is exactly
        how it went unlogged.
        """
        import logging

        connector = self._connector()
        connector.execute_query.return_value = Mock(success=True, sql_return=[])
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=True))

        with caplog.at_level(logging.WARNING):
            result = tool.execute_sql("SELECT 1; DROP TABLE users")

        assert result.success == 0
        assert "statement-shape rules" in caplog.text
        # The violation CODE, not the prose: `validate_read_only_sql` returns a
        # code so each caller words its own error, which also gives the log a
        # stable value to aggregate on.
        assert logged_fields(caplog.text)["rule"] == "multi_statement"
        # And the caller's own wording still reaches the model.
        assert "Multi-statement" in (result.error or "")

    def test_shallow_copy_can_still_force_read_only(self):
        """Pins the contract datus.validation.llm_runner depends on: it copies a
        write-capable tool and flips ``.read_only`` to True on the copy.
        """
        import copy as _copy

        connector = self._connector()
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=False))
        read_only_tool = _copy.copy(tool)
        read_only_tool.read_only = True

        assert read_only_tool.read_only is True
        assert tool.read_only is False

    def test_assignment_can_tighten_but_not_relax(self):
        """The setter mirrors ``AgentConfig.harden_sql_read_only``: a caller may
        harden an instance, but may not hand a write-capable view of a read-only
        deployment to anything downstream.
        """
        connector = self._connector()
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=False))

        tool.read_only = True
        assert tool.read_only is True

        tool.read_only = False
        assert tool.read_only is True

    def test_deployment_read_only_cannot_be_relaxed_by_assignment(self):
        connector = self._connector()
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=True))

        tool.read_only = False

        assert tool.read_only is True
        assert tool.execute_sql("INSERT INTO users VALUES (1)").success == 0

    def test_min_max_rows_forwarded_to_write(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        mock_connector.execute_insert.return_value = Mock(success=True, row_count=5)

        tool = self._make_tool(mock_connector)
        # Affected 5 rows but max_rows=1 → DML safety bound violated.
        result = tool.execute_sql("INSERT INTO users VALUES (1)", max_rows=1)

        assert result.success == 0
        assert "above max_rows" in result.error

    @pytest.mark.parametrize(
        "sql",
        [
            "MERGE INTO target t USING source s ON t.id = s.id WHEN MATCHED THEN UPDATE SET name = s.name",
            "GRANT SELECT ON users TO bob",
            "TRUNCATE TABLE users",
            "CREATE DATABASE blockchain",
        ],
    )
    def test_non_read_non_dml_routes_to_generic_execute(self, sql):
        """MERGE / GRANT / TRUNCATE / CREATE DATABASE are not pre-rejected — the
        permission layer gates them and the tool executes them generically."""
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        mock_connector.execute_ddl.return_value = Mock(success=True)

        tool = self._make_tool(mock_connector)
        result = tool.execute_sql(sql)

        assert result.success == 1
        mock_connector.execute_ddl.assert_called_once()

    def test_rejects_multi_statement(self):
        """Multi-statement scripts are still refused — one statement per call."""
        tool = self._make_tool()
        result = tool.execute_sql("INSERT INTO a VALUES (1); DELETE FROM a")

        assert result.success == 0

    def test_sql_file_path_routes_by_content(self, tmp_path):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []
        mock_connector.execute_insert.return_value = Mock(success=True, row_count=1)

        sql_file = tmp_path / "insert.sql"
        sql_file.write_text("INSERT INTO users VALUES (1)", encoding="utf-8")

        mock_config = _mock_agent_config()
        mock_config.active_model.return_value.model = "gpt-5.4"
        mock_config.project_root = str(tmp_path)

        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(mock_connector, agent_config=mock_config)

        result = tool.execute_sql("insert.sql")

        assert result.success == 1
        assert result.result["sql_type"] == "insert"

    def test_available_tools_exposes_execute_sql_only(self):
        mock_connector = Mock()
        mock_connector.dialect = "sqlite"
        mock_connector.get_databases.return_value = []

        tool = self._make_tool(mock_connector)
        tool_names = {t.name for t in tool.available_tools()}

        assert "execute_sql" in tool_names
        # The legacy split tools are internal-only now.
        assert "read_query" not in tool_names
        assert "execute_ddl" not in tool_names
        assert "execute_write" not in tool_names


class TestDBFuncToolWritePathsHonorReadOnly:
    """Every write entry point, not just ``execute_sql``.

    ``execute_sql`` dispatches to ``execute_write``/``execute_ddl`` and gates
    before it does, but all three are callable directly, and gen_job mounts
    ``transfer_query_result`` as a tool of its own. A deployment-wide read-only
    posture that only covered the dispatcher would leave those reachable.
    """

    @staticmethod
    def _build(connector, **kwargs):
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(connector, **kwargs)

    @staticmethod
    def _connector():
        connector = Mock()
        connector.dialect = "sqlite"
        connector.get_databases.return_value = []
        connector.execute_insert.return_value = Mock(success=True, row_count=1)
        connector.execute_ddl.return_value = Mock(success=True)
        return connector

    def test_execute_ddl_is_refused(self):
        connector = self._connector()
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=True))

        result = tool.execute_ddl("CREATE TABLE t (a int)")

        assert result.success == 0
        assert "read-only" in (result.error or "")
        connector.execute_ddl.assert_not_called()

    def test_execute_write_is_refused(self):
        connector = self._connector()
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=True))

        result = tool.execute_write("INSERT INTO users VALUES (1)")

        assert result.success == 0
        assert "read-only" in (result.error or "")
        connector.execute_insert.assert_not_called()

    def test_transfer_query_result_is_refused(self):
        """``source_sql`` is read-only, but the transfer WRITES to the target
        datasource — CREATE TABLE / TRUNCATE / INSERT — without ever going
        through ``execute_sql``.
        """
        connector = self._connector()
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=True))
        tool._get_connector = Mock(side_effect=AssertionError("must refuse before touching a connector"))

        result = tool.transfer_query_result(
            source_sql="SELECT * FROM users",
            target_table="copy_of_users",
            target_datasource="warehouse",
        )

        assert result.success == 0
        assert "read-only" in (result.error or "")

    def test_read_only_agent_is_refused_too(self):
        """The gate is the effective posture, so a read-only agent on a writable
        deployment is covered by the same check.
        """
        connector = self._connector()
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=False), read_only=True)

        assert tool.execute_ddl("CREATE TABLE t (a int)").success == 0
        assert tool.execute_write("INSERT INTO users VALUES (1)").success == 0

    def test_write_paths_still_work_by_default(self):
        """The gate is opt-in — the default posture is unchanged."""
        connector = self._connector()
        tool = self._build(connector, agent_config=_mock_agent_config(sql_read_only=False))

        assert tool.execute_ddl("CREATE TABLE t (a int)").success == 1
        connector.execute_ddl.assert_called_once()


class TestDBFuncToolExecuteReadEnforced:
    """execute_read_enforced: the single policy-enforced raw-read path shared by
    read_query and the report/dashboard artifact query executors. It must reject
    multi-statement / non-read SQL and apply the SQL policy before the statement
    reaches the engine — the guard the artifact save paths previously bypassed."""

    def _make_tool(self, connector, agent_config=None):
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(connector, agent_config=agent_config)

    def _connector(self):
        connector = Mock()
        connector.dialect = "sqlite"
        connector.get_databases.return_value = []
        exec_result = Mock()
        exec_result.success = True
        exec_result.sql_return = [{"n": 1}]
        connector.execute_query.return_value = exec_result
        return connector

    def test_readonly_select_executes_and_returns_raw_result(self):
        connector = self._connector()
        tool = self._make_tool(connector)

        result = tool.execute_read_enforced("SELECT 1 AS n", connector)

        assert result.success is True
        connector.execute_query.assert_called_once()
        args, kwargs = connector.execute_query.call_args
        assert args[0] == "SELECT 1 AS n"
        assert kwargs["result_format"] == "list"

    def test_multi_statement_rejected_without_touching_connector(self):
        connector = self._connector()
        tool = self._make_tool(connector)

        result = tool.execute_read_enforced("SELECT 1; DROP TABLE t", connector)

        assert result.success is False
        assert "Multi-statement" in result.error
        connector.execute_query.assert_not_called()

    def test_non_read_statement_rejected(self):
        connector = self._connector()
        tool = self._make_tool(connector)

        result = tool.execute_read_enforced("INSERT INTO t VALUES (1)", connector)

        assert result.success is False
        connector.execute_query.assert_not_called()

    @pytest.mark.parametrize("timeout", [None, 60])
    def test_policy_rewrite_is_executed_verbatim(self, timeout):
        connector = self._connector()
        tool = self._make_tool(connector)

        runtime = Mock()
        runtime.before_sql_read.return_value = SimpleNamespace(
            allowed=True, sql="SELECT 1 AS n LIMIT 100", applied_policies=[]
        )
        runtime.after_read_result.side_effect = lambda result, **kwargs: SimpleNamespace(
            allowed=True, result=result, applied_policies=[]
        )
        with patch("datus.tools.policy_runtime.PolicyRuntime", return_value=runtime):
            result = tool.execute_read_enforced("SELECT 1 AS n", connector, query_timeout_seconds=timeout)

        assert result.success is True
        options = {} if timeout is None else {"query_timeout_seconds": timeout}
        connector.execute_query.assert_called_once_with("SELECT 1 AS n LIMIT 100", result_format="list", **options)

    def test_policy_denial_surfaces_as_failure_without_executing(self):
        connector = self._connector()
        tool = self._make_tool(connector)

        runtime = Mock()
        runtime.before_sql_read.return_value = SimpleNamespace(
            allowed=False, sql=None, reason="denied by policy", applied_policies=[]
        )
        with patch("datus.tools.policy_runtime.PolicyRuntime", return_value=runtime):
            result = tool.execute_read_enforced("SELECT 1 AS n", connector)

        assert result.success is False
        assert "denied by policy" in result.error
        connector.execute_query.assert_not_called()

    def test_reference_read_cannot_pass_after_policy_limit_or_result_truncation(self):
        connector = self._connector()
        tool = self._make_tool(connector)
        runtime = Mock()
        runtime.before_sql_read.return_value = SimpleNamespace(
            allowed=True, sql="SELECT 1 AS n LIMIT 1", applied_policies=["row_limit"]
        )
        with patch("datus.tools.policy_runtime.PolicyRuntime", return_value=runtime):
            result = tool.read_query("SELECT 1 AS n", compress=False)
        assert not result.success and "rewrote the reference SQL" in result.error
        connector.execute_query.assert_not_called()

        runtime.before_sql_read.return_value = SimpleNamespace(allowed=True, sql=None, applied_policies=[])
        runtime.after_read_result.return_value = SimpleNamespace(
            allowed=True, result=[], applied_policies=["row_limit"]
        )
        with patch("datus.tools.policy_runtime.PolicyRuntime", return_value=runtime):
            result = tool.read_query("SELECT 1 AS n", compress=False)
        assert not result.success and "transformed the reference result" in result.error

    def test_policy_rewrite_to_non_read_is_rejected(self):
        connector = self._connector()
        tool = self._make_tool(connector)

        runtime = Mock()
        runtime.before_sql_read.return_value = SimpleNamespace(allowed=True, sql="DROP TABLE t", applied_policies=[])
        with patch("datus.tools.policy_runtime.PolicyRuntime", return_value=runtime):
            result = tool.execute_read_enforced("SELECT 1 AS n", connector)

        assert result.success is False
        connector.execute_query.assert_not_called()


class TestDBFuncToolGuardEstimatedRows:
    """guard_estimated_rows: EXPLAIN-based pre-flight row-count guard. Blocks a
    query whose optimizer estimate exceeds the ceiling before it executes;
    fail-open on anything it can't measure."""

    def _make_tool(self, connector):
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(connector)

    def _connector_with_explain(self, explain_rows, dialect="starrocks", success=True):
        connector = Mock()
        connector.dialect = dialect
        connector.get_databases.return_value = []
        explain_result = Mock()
        explain_result.success = success
        explain_result.sql_return = explain_rows
        connector.execute_query.return_value = explain_result
        return connector

    def test_oversize_estimate_is_rejected_with_actionable_message(self):
        connector = self._connector_with_explain([{"plan": "CROSS JOIN cardinality: 9006993124"}])
        tool = self._make_tool(connector)

        result = tool.guard_estimated_rows("SELECT * FROM a, b", connector)

        assert result.success == 0
        assert "9,006,993,124" in result.error
        # EXPLAIN must be planning-only — never the bare statement.
        assert connector.execute_query.call_args[0][0].startswith("EXPLAIN ")

    def test_multi_statement_rejected_before_explain_runs(self):
        # A driver that splits statements would run the DROP as part of
        # ``EXPLAIN SELECT 1; DROP TABLE t`` — reject before EXPLAIN is issued.
        connector = self._connector_with_explain([{"plan": "cardinality: 10"}])
        tool = self._make_tool(connector)

        result = tool.guard_estimated_rows("SELECT 1; DROP TABLE t", connector)

        assert result.success == 0
        connector.execute_query.assert_not_called()

    def test_estimate_under_ceiling_allows_query(self):
        connector = self._connector_with_explain([{"plan": "cardinality: 42"}])
        tool = self._make_tool(connector)

        assert tool.guard_estimated_rows("SELECT 1", connector) is None

    def test_boundary_around_the_ceiling(self):
        from datus.tools.sql_guard import MAX_ESTIMATED_ROWS

        # At the ceiling → allowed; one row over → rejected.
        at_ceiling = self._connector_with_explain([{"plan": f"cardinality: {MAX_ESTIMATED_ROWS}"}])
        assert self._make_tool(at_ceiling).guard_estimated_rows("SELECT 1", at_ceiling) is None

        over = self._connector_with_explain([{"plan": f"cardinality: {MAX_ESTIMATED_ROWS + 1}"}])
        assert self._make_tool(over).guard_estimated_rows("SELECT 1", over).success == 0

    def test_explain_raising_fails_open(self):
        connector = Mock()
        connector.dialect = "starrocks"
        connector.get_databases.return_value = []
        connector.execute_query.side_effect = RuntimeError("EXPLAIN unsupported")
        tool = self._make_tool(connector)

        assert tool.guard_estimated_rows("SELECT 1", connector) is None

    def test_explain_unsuccessful_fails_open(self):
        connector = self._connector_with_explain([], success=False)
        tool = self._make_tool(connector)

        assert tool.guard_estimated_rows("SELECT 1", connector) is None

    def test_unparseable_dialect_fails_open(self):
        connector = self._connector_with_explain([{"detail": "SCAN t"}], dialect="sqlite")
        tool = self._make_tool(connector)

        assert tool.guard_estimated_rows("SELECT 1", connector) is None


class TestExecuteSqlWriteLaundering:
    """A write that carries a read must not run while a policy context exists.

    `execute_sql` routes reads through `execute_read_enforced`, where the plugin
    rewrites them — but DML and DDL went straight to the connector. So a caller
    restricted to two stores could ask chat for
    `CREATE TABLE mine AS SELECT * FROM orders` and end up owning every row the
    policy withholds, in a table no policy covers. Found end-to-end, not by any
    unit test: the console path had the same hole and was fixed on its own.
    """

    def _tool(self, connector, policy_context, *, default_datasource="warehouse"):
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as sem,
        ):
            rag.return_value.schema_store.table_size.return_value = 0
            sem.return_value.get_size.return_value = 0
            # `_mock_agent_config`, not a bare `Mock()`: a bare Mock answers
            # every attribute with a truthy Mock, so `sql_read_only` would read
            # as on and these write-path assertions would fail for a reason
            # unrelated to what they test.
            config = _mock_agent_config()
            config.active_model.return_value.model = "gpt-4o"
            config.policy_context = policy_context
            tool = DBFuncTool(connector, agent_config=config, default_datasource=default_datasource)
        return tool

    def _connector(self):
        c = Mock()
        c.dialect = "postgresql"
        c.get_databases.return_value = []
        c.execute_ddl.return_value = Mock(success=True)
        c.execute_insert.return_value = Mock(success=True, row_count=1)
        return c

    SCOPED = {"row_filter": {"access_mode": "scoped", "store_ids": ["S001"]}}

    @pytest.mark.parametrize(
        "sql",
        [
            "CREATE TABLE mine AS SELECT * FROM orders",
            "INSERT INTO mine SELECT * FROM orders",
            # sqlglot cannot parse this and returns an opaque Command.
            "CREATE TABLE mine AS TABLE orders",
            "COPY orders TO '/tmp/orders.csv'",
        ],
    )
    def test_a_write_that_reads_is_refused(self, sql):
        connector = self._connector()
        tool = self._tool(connector, self.SCOPED)

        result = tool.execute_sql(sql)

        assert result.success == 0
        assert "no implementation is loaded" in result.error
        connector.execute_ddl.assert_not_called()
        connector.execute_insert.assert_not_called()

    @pytest.mark.parametrize(
        "entry,sql,method",
        [
            ("execute_sql", "INSERT INTO mine SELECT * FROM orders", "execute_insert"),
            ("execute_write", "INSERT INTO mine SELECT * FROM orders", "execute_insert"),
            ("execute_ddl", "CREATE TABLE mine AS SELECT * FROM orders", "execute_ddl"),
        ],
    )
    @pytest.mark.parametrize("fixed,allowed", [("protected", False), ("native", True), (None, False)])
    def test_write_reads_respect_connector_binding(self, datasource_policy, entry, sql, method, fixed, allowed):
        connector = self._connector()
        tool = self._tool(connector, {"tenant": "west"}, default_datasource=fixed)
        result = getattr(tool, entry)(sql, datasource="other")
        assert result.success == int(allowed), result.error
        if allowed:
            getattr(connector, method).assert_called_once_with(sql)
        else:
            getattr(connector, method).assert_not_called()

    def test_a_plain_write_still_runs(self):
        """Enabling a policy must not turn the agent read-only."""
        connector = self._connector()
        tool = self._tool(connector, self.SCOPED)

        result = tool.execute_sql("CREATE TABLE plain_t (id int)")

        assert result.success == 1
        connector.execute_ddl.assert_called_once()

    def test_without_policies_the_same_write_is_allowed(self):
        connector = self._connector()
        tool = self._tool(connector, {})

        result = tool.execute_sql("CREATE TABLE mine AS SELECT * FROM orders")

        assert result.success == 1
        connector.execute_ddl.assert_called_once()

    @pytest.mark.parametrize(
        "sql", ["CREATE TABLE mine AS SELECT * FROM orders", "INSERT INTO mine SELECT * FROM orders"]
    )
    def test_profile_only_masking_refuses_read_carrying_writes(self, monkeypatch, sql):
        connector = self._connector()
        tool = self._tool(connector, {})
        tool.agent_config.active_plugin_names = lambda: {"sql-policy"}
        tool.agent_config.get_plugin_profile = lambda _: {
            "column_masking": [{"column": "orders.phone", "mask": "last4"}]
        }
        runtime = SimpleNamespace(
            validate_context=lambda _: SimpleNamespace(allowed=True), requires_bound_read=lambda _: True
        )
        monkeypatch.setattr(
            "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
            lambda _: {"sql-policy": lambda _: runtime},
        )
        result = tool.execute_sql(sql)
        assert result.success == 0
        assert "column masking" in result.error
        connector.execute_ddl.assert_not_called()
        connector.execute_insert.assert_not_called()


class TestMcpFactoriesHonorDeploymentReadOnly:
    """``create_dynamic`` / ``create_static`` are the MCP server's construction
    path (``mcp_server._create_context`` and ``_init_tools`` loop over the tool
    registry and call them generically). Neither can pass ``read_only``, so this
    is the path the deployment switch has to cover on its own — testing
    ``__init__`` alone would miss it entirely.
    """

    @staticmethod
    def _config(**attrs):
        config = _mock_agent_config(**attrs)
        config.project_name = "proj"
        return config

    def _build(self, factory, config):
        manager = Mock()
        manager.get_conn.return_value = Mock(dialect="sqlite")
        with (
            patch("datus.tools.func_tool.database.db_manager_instance", return_value=manager),
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG"),
            patch("datus.tools.func_tool.database.metadata_fts_enabled", return_value=False),
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return factory(config)

    def test_create_dynamic_inherits_deployment_read_only(self):
        """``.read_only`` reports the posture the write paths will enforce, not
        the constructor argument — the factory passes no ``read_only`` at all,
        so anything reading the attribute would otherwise be told this MCP tool
        is writable on a hardened deployment."""
        tool = self._build(DBFuncTool.create_dynamic, self._config(sql_read_only=True))

        assert tool.read_only is True
        assert tool._read_only is False  # nothing passed it; the config supplied it

    def test_create_static_inherits_deployment_read_only(self):
        tool = self._build(DBFuncTool.create_static, self._config(sql_read_only=True))

        assert tool.read_only is True

    def test_create_dynamic_rejects_writes_end_to_end(self):
        """The property is only meaningful if execute_sql actually refuses."""
        tool = self._build(DBFuncTool.create_dynamic, self._config(sql_read_only=True))
        connector = Mock()
        connector.dialect = "sqlite"
        tool._get_connector = Mock(return_value=connector)

        result = tool.execute_sql("INSERT INTO users VALUES (1)")

        assert result.success == 0
        assert "read-only" in (result.error or "")
        connector.execute_insert.assert_not_called()

    def test_create_dynamic_stays_writable_by_default(self):
        tool = self._build(DBFuncTool.create_dynamic, self._config(sql_read_only=False))

        assert tool.read_only is False


class TestUploadsCatalogSqlGuard:
    """``execute_sql`` must not let model-authored SQL read arbitrary files.

    The uploads catalog is a DuckDB datasource with external file access on —
    that is what makes a lazy view over a spreadsheet work. Reached through a
    hand-written ``read_csv_auto('/etc/passwd')`` the same capability reads
    anything the process can see, routing around the filesystem path policy that
    is the agent's only containment boundary.
    """

    def _make_tool(self, *, datasources=("local_files",), default="local_files", registered=("jeffshop_q3",)):
        import contextlib

        from datus.tools.db_tools.db_manager import DBManager

        catalog = Mock()
        catalog.execute.return_value.fetchall.return_value = [(name, None) for name in registered]

        connector = Mock()
        connector.dialect = "duckdb"
        connector.get_databases.return_value = []
        connector.exclusive_connection = lambda: contextlib.nullcontext(catalog)
        manager = Mock(spec=DBManager)
        manager.get_conn.return_value = connector
        config = _mock_agent_config()
        config.current_datasource = default
        config.current_db_configs.return_value = {name: Mock(type="duckdb") for name in datasources}
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(manager, agent_config=config), connector

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM read_csv_auto('/etc/passwd')",
            "SELECT * FROM read_parquet('/data/secret.parquet')",
            "SELECT * FROM read_xlsx('/tmp/other.xlsx')",
            "SELECT read_text('/etc/hosts')",
            "SELECT * FROM glob('/**')",
            "SELECT * FROM (SELECT * FROM read_csv_auto('/etc/passwd')) t",
            # SQL is case-insensitive and tolerates space before the paren, so a
            # gate that is not would be trivially sidestepped.
            "SELECT * FROM READ_CSV_AUTO('/etc/passwd')",
            "SELECT * FROM Read_Csv_Auto('/etc/passwd')",
            "SELECT * FROM read_csv_auto ('/etc/passwd')",
        ],
    )
    def test_rejects_file_reading_sql_on_the_uploads_datasource(self, sql):
        tool, connector = self._make_tool()

        result = tool.execute_sql(sql, datasource="local_files")

        assert result.success == 0
        assert "load_file_as_table" in result.error
        # Rejected before touching the database at all.
        connector.execute_query.assert_not_called()

    def test_catalog_is_read_while_the_connector_lock_is_held(self):
        """The whole read, not just the handle, has to be inside the lock.

        Regression: the guard took the connection out of ``exclusive_connection``
        and queried it afterwards. ``DuckDBPyConnection`` is not thread-safe, and
        an LLM emitting parallel tool calls makes concurrent reads the normal
        case — observed in a real session as batches of N parallel ``execute_sql``
        where exactly N-1 were refused as "not a table registered" for a table
        that was registered, and under sustained load as a segfault.
        """
        import contextlib

        from datus.tools.db_tools.db_manager import DBManager

        held = []
        # Recorded rather than asserted inside the mock: the guard wraps the read
        # in ``except Exception``, so an assert raised in here would be swallowed
        # and the test would pass against the very bug it exists to catch.
        locked_during_read = []
        catalog = Mock()

        def execute(*args, **kwargs):
            locked_during_read.append(bool(held))
            result = Mock()
            result.fetchall.return_value = [("jeffshop_q3", None)]
            return result

        catalog.execute.side_effect = execute

        @contextlib.contextmanager
        def exclusive():
            held.append(True)
            try:
                yield catalog
            finally:
                held.pop()

        connector = Mock()
        connector.dialect = "duckdb"
        connector.get_databases.return_value = []
        connector.exclusive_connection = exclusive
        manager = Mock(spec=DBManager)
        manager.get_conn.return_value = connector
        config = _mock_agent_config()
        config.current_datasource = "local_files"
        config.current_db_configs.return_value = {"local_files": Mock(type="duckdb")}
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(manager, agent_config=config)

        result = tool.execute_sql("SELECT * FROM jeffshop_q3", datasource="local_files")

        assert locked_during_read, "the guard never read the catalog"
        assert all(locked_during_read), "catalog read happened outside exclusive_connection()"
        assert "not a table registered" not in (result.error or "")

    def test_unreadable_catalog_is_not_reported_as_an_unregistered_table(self):
        """A failed catalog read must not read as "your table does not exist".

        The two are opposite instructions to the model: one says retry, the other
        says the registration it just did was a no-op — so it re-registers, re-lists,
        and re-runs the same query. Distinguishable only if the read is allowed to
        fail rather than returning an empty catalog.
        """
        tool, _ = self._make_tool()
        tool._get_connector = Mock(side_effect=RuntimeError("database is locked"))

        result = tool.execute_sql("SELECT * FROM jeffshop_q3", datasource="local_files")

        assert result.success == 0
        assert "unavailable" in result.error
        assert "not a table registered" not in result.error

    def test_allows_ordinary_reads_of_registered_tables(self):
        """Asserting only "no rejection message" would also pass if the query
        never ran, so check it reached the connector."""
        tool, connector = self._make_tool()

        result = tool.execute_sql("SELECT region, sum(amount) FROM jeffshop_q3 GROUP BY 1", datasource="local_files")

        assert "not a table registered" not in (result.error or "")
        connector.execute_query.assert_called()

    def test_a_column_named_like_a_reader_is_not_mistaken_for_one(self):
        """The function gate matches ``name(``; a bare identifier must not trip it."""
        tool, connector = self._make_tool()

        result = tool.execute_sql("SELECT read_csv_auto FROM jeffshop_q3", datasource="local_files")

        assert "cannot be called directly" not in (result.error or "")
        connector.execute_query.assert_called()

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM '/data/tenants/other/proj/x.parquet'",
            "SELECT * FROM '/data/tenants/*/**/*.csv'",
            "SELECT a.k FROM jeffshop_q3 a JOIN '/tmp/y.parquet' b ON a.k = b.k",
        ],
    )
    def test_rejects_a_bare_path_used_as_a_table(self, sql):
        """DuckDB's replacement scan reads the file with no function call to catch
        and a statement that parses as a plain SELECT — the statement-class gate
        and a function-name check both pass it."""
        tool, connector = self._make_tool()

        result = tool.execute_sql(sql, datasource="local_files")

        assert result.success == 0
        assert "not a table registered" in result.error
        connector.execute_query.assert_not_called()

    def test_rejects_an_unregistered_table_name(self):
        tool, _ = self._make_tool()
        result = tool.execute_sql("SELECT * FROM someone_elses_table", datasource="local_files")
        assert result.success == 0

    def test_fails_closed_when_the_catalog_cannot_be_read(self):
        """Without the catalog there is no way to authorise a reference, and this
        gate is the boundary."""
        tool, connector = self._make_tool()
        connector.exclusive_connection = Mock(side_effect=RuntimeError("catalog gone"))

        result = tool.execute_sql("SELECT * FROM jeffshop_q3", datasource="local_files")

        assert result.success == 0
        assert "unavailable" in result.error

    @pytest.mark.parametrize(
        "sql",
        [
            "ATTACH '/data/tenants/other/x.duckdb' AS other",
            "COPY (SELECT 1) TO '/tmp/exfil.csv'",
            "CREATE TABLE t AS SELECT 1",
            "DROP VIEW jeffshop_q3",
            "INSTALL httpfs",
            "EXPORT DATABASE '/tmp/dump'",
        ],
    )
    def test_rejects_non_read_statements_on_the_uploads_datasource(self, sql):
        """A function-name check alone is not a boundary: ATTACH and COPY TO are
        not function calls, and both reach outside the project — ATTACH onto the
        shared tenant volume, COPY TO writing anywhere the process can."""
        tool, connector = self._make_tool()

        result = tool.execute_sql(sql, datasource="local_files")

        assert result.success == 0
        assert "Only read queries are allowed" in result.error
        connector.execute_ddl.assert_not_called()
        connector.execute_query.assert_not_called()

    def test_unparseable_sql_fails_closed_on_the_uploads_datasource(self):
        tool, _ = self._make_tool()
        result = tool.execute_sql("this is not sql at all ((", datasource="local_files")
        assert result.success == 0

    def test_writes_still_allowed_on_other_datasources(self):
        """The tightening is scoped to the uploads catalog; a project's own
        datasource keeps whatever posture it had."""
        tool, connector = self._make_tool(datasources=("warehouse", "local_files"), default="warehouse")

        result = tool.execute_sql("CREATE TABLE t AS SELECT 1", datasource="warehouse")

        assert "Only read queries are allowed" not in (result.error or "")
        connector.execute_ddl.assert_called()

    def test_guard_applies_when_the_uploads_catalog_is_the_default(self):
        """Reached via the default route, not just an explicit datasource argument."""
        tool, connector = self._make_tool()
        result = tool.execute_sql("SELECT * FROM read_csv_auto('/etc/passwd')")
        assert result.success == 0
        assert "load_file_as_table" in result.error
        connector.execute_query.assert_not_called()

    def test_other_datasources_are_left_alone(self):
        """A project's own DuckDB datasource had this reach before uploads existed;
        narrowing it here would be an unrelated behaviour change."""
        tool, _ = self._make_tool(datasources=("warehouse", "local_files"), default="warehouse")
        result = tool.execute_sql("SELECT * FROM read_csv_auto('/data/lake/x.csv')", datasource="warehouse")
        assert "load_file_as_table" not in (result.error or "")


class TestLoadFileAsTableIsExposed:
    """Two different surfaces, and only one of them is what the model sees.

    ``all_tools_name()`` feeds VALID_TOOL_METHODS and the permission registry;
    ``available_tools()`` is the list actually handed to the LLM and is
    hand-curated, not derived from the former. A tool present in the first and
    absent from the second is registered, permissioned, catalogued — and
    uncallable.
    """

    def _make_tool(self, datasources):
        from datus.tools.db_tools.db_manager import DBManager

        connector = Mock()
        connector.dialect = "postgresql"
        connector.get_databases.return_value = []
        manager = Mock(spec=DBManager)
        manager.get_conn.return_value = connector
        config = _mock_agent_config()
        config.current_datasource = datasources[0]
        config.current_db_configs.return_value = {name: Mock(type="postgresql") for name in datasources}
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(manager, agent_config=config)

    def test_registered_on_the_agent_tool_surface(self):
        """VALID_TOOL_METHODS and the permission registry both derive from this."""
        assert "load_file_as_table" in DBFuncTool.all_tools_name()

    def test_not_treated_as_an_internal_dispatch_helper(self):
        assert "load_file_as_table" not in DBFuncTool._INTERNAL_SQL_METHODS

    def test_mounted_for_the_llm_when_the_uploads_catalog_exists(self):
        tool = self._make_tool(["warehouse", "local_files"])
        assert "load_file_as_table" in [item.name for item in tool.available_tools()]

    def test_not_mounted_without_an_uploads_catalog(self):
        """On a CLI install there is no catalog to load into, so the tool would
        exist only to return "datasource not configured"."""
        tool = self._make_tool(["warehouse"])
        assert "load_file_as_table" not in [item.name for item in tool.available_tools()]

    def test_single_connector_mode_still_builds_its_tool_list(self):
        """Legacy single-connector mode names no datasources at all; the mount
        check must not assume the attribute exists."""
        connector = Mock()
        connector.dialect = "sqlite"
        connector.get_databases.return_value = []
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(connector)

        names = [item.name for item in tool.available_tools()]
        assert "execute_sql" in names
        assert "load_file_as_table" not in names


class TestVscodeSessionsAreRefused:
    """A vscode session's workspace lives on the client, so there is no
    server-side path to resolve — ``_resolve_workspace_root`` reports "." there
    rather than leaking the daemon CWD. Resolving against that would produce a
    "File not found" nobody can explain.
    """

    def _make_tool(self, client_source):
        import contextlib

        from datus.tools.db_tools.db_manager import DBManager

        connector = Mock()
        connector.dialect = "duckdb"
        connector.get_databases.return_value = []
        connector.exclusive_connection = lambda: contextlib.nullcontext(Mock())
        manager = Mock(spec=DBManager)
        manager.get_conn.return_value = connector
        config = _mock_agent_config()
        config._client_source = client_source
        config.current_datasource = "local_files"
        config.current_db_configs.return_value = {"local_files": Mock(type="duckdb")}
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(manager, agent_config=config)

    def test_vscode_gets_an_explanation_not_a_missing_file(self):
        tool = self._make_tool("vscode")

        result = tool.load_file_as_table(path="book.xlsx")

        assert result.success == 0
        assert "vscode" in result.error
        assert "not found" not in result.error.lower()

    def test_web_sessions_are_unaffected(self):
        tool = self._make_tool("web")
        result = tool.load_file_as_table(path="definitely-absent.xlsx")
        assert "vscode" not in (result.error or "")


class TestFilesystemRootPlumbing:
    """``load_file_as_table`` resolves relative paths against this anchor, and it
    must be the same one the node's filesystem tools use — otherwise a path the
    model just got back from ``glob`` lands somewhere else.
    """

    def test_explicit_root_wins_over_project_root(self, tmp_path):
        from datus.tools.db_tools.db_manager import DBManager

        (tmp_path / "here.csv").write_text("a\n1\n")
        manager = Mock(spec=DBManager)
        manager.get_conn.return_value = Mock(dialect="duckdb", get_databases=Mock(return_value=[]))
        config = _mock_agent_config()
        config.project_root = str(tmp_path / "elsewhere")
        config.filesystem_allowlist = None
        config.path_manager = None
        config.current_datasource = "local_files"
        config.current_db_configs.return_value = {"local_files": Mock(type="duckdb")}
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            tool = DBFuncTool(manager, agent_config=config, filesystem_root=str(tmp_path))

        resolved = tool._resolve_data_file("here.csv")
        assert resolved.resolved == (tmp_path / "here.csv")

    def test_every_node_construction_site_passes_the_anchor(self):
        """A site that forgets it is the whole failure mode, and there are
        nineteen of them across eleven files — so it is asserted rather than left
        to review. Reads the sources instead of booting every node: what
        regresses is a new construction site, and that is a diff between two
        lists.

        Deliberately not solved by a shared factory: several node tests patch
        ``<module>.DBFuncTool`` as their seam, and routing construction elsewhere
        breaks that seam for reasons unrelated to what they test.
        """
        import pathlib
        import re

        node_dir = pathlib.Path(__file__).resolve().parents[4] / "datus" / "agent" / "node"
        offenders = []
        for path in sorted(node_dir.glob("*.py")):
            text = path.read_text()
            for match in re.finditer(r"DBFuncTool\(", text):
                # Slice out this call's argument list by paren balance.
                start_index = match.end()
                depth, index = 1, start_index
                while index < len(text) and depth:
                    depth += (text[index] == "(") - (text[index] == ")")
                    index += 1
                if "filesystem_root" not in text[start_index:index]:
                    line = text.count("\n", 0, match.start()) + 1
                    offenders.append(f"{path.name}:{line}")
        assert offenders == [], f"DBFuncTool built without filesystem_root: {offenders}"


class TestHeaderRowNormalisation:
    """``header_row`` is the one optional the tool schema types as a number, so
    the "unspecified" value a model sends is 0 rather than an omitted key."""

    def _tool(self):
        import contextlib

        from datus.tools.db_tools.db_manager import DBManager

        connector = Mock()
        connector.dialect = "duckdb"
        connector.db_path = "/tmp/local_files.duckdb"
        connector.get_databases.return_value = []
        connector.exclusive_connection = lambda: contextlib.nullcontext(Mock())
        manager = Mock(spec=DBManager)
        manager.get_conn.return_value = connector
        config = _mock_agent_config()
        config._client_source = "web"
        config.current_datasource = "local_files"
        config.current_db_configs.return_value = {"local_files": Mock(type="duckdb")}
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as mock_rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as mock_sem,
        ):
            mock_rag.return_value.schema_store.table_size.return_value = 0
            mock_sem.return_value.get_size.return_value = 0
            return DBFuncTool(manager, agent_config=config)

    def _capture(self, tmp_path, **kwargs):
        from types import SimpleNamespace

        tool = self._tool()
        book = tmp_path / "book.xlsx"
        book.write_bytes(b"")
        tool._resolve_data_file = lambda path: SimpleNamespace(resolved=book, display=path)
        captured = {}

        def load_file(*_args, **call_kwargs):
            captured.update(call_kwargs)
            return [], []

        with (
            patch("datus.tools.func_tool.database.load_file", side_effect=load_file),
            patch("datus.tools.func_tool.database.registered_objects", return_value={}),
        ):
            tool.load_file_as_table(path="book.xlsx", **kwargs)
        return captured

    def test_zero_means_unspecified(self, tmp_path):
        """Rows are 1-based, so 0 taken literally fails every sheet with
        "header_row must be 1 or greater" and the whole file reads as unloadable.
        Observed in real traffic: the session's inspect call carried
        ``header_row: 0``, where it happened to be ignored."""
        assert self._capture(tmp_path, header_row=0)["header_row"] is None

    def test_a_real_header_row_is_passed_through(self, tmp_path):
        assert self._capture(tmp_path, header_row=3)["header_row"] == 3

    def test_a_negative_row_is_still_a_mistake(self, tmp_path):
        """Not folded into "unspecified": nothing sends -1 by accident, and
        silently auto-detecting would hide a caller bug."""
        assert self._capture(tmp_path, header_row=-1)["header_row"] == -1

    def test_inspection_passes_region_and_evidence_options(self, tmp_path):
        """Forward the requested region and evidence fields to spreadsheet inspection."""
        from types import SimpleNamespace

        tool = self._tool()
        book = tmp_path / "book.xlsx"
        book.write_bytes(b"")
        tool._resolve_data_file = lambda path: SimpleNamespace(resolved=book, display=path)
        with patch("datus.tools.func_tool.database.inspect_file", return_value={"sheet_details": []}) as inspect:
            result = tool.load_file_as_table(
                path="book.xlsx",
                sheet="Projects",
                inspect_only=True,
                range="CU1:CX10",
                include=["values", "formulas", "merges"],
            )
        assert result.success == 1
        assert result.result == {"sheet_details": []}
        assert inspect.call_args.kwargs["cell_range"] == "CU1:CX10"
        assert inspect.call_args.kwargs["include"] == ["values", "formulas", "merges"]
        assert inspect.call_args.kwargs["sheet"] == "Projects"

    @pytest.mark.parametrize("suffix", [".xlsx", ".XLSX", ".xlsm"])
    def test_spreadsheet_inspection_does_not_resolve_a_connector(self, tmp_path, suffix):
        """Spreadsheet metadata reads must succeed without opening or locking DuckDB."""
        from types import SimpleNamespace

        import openpyxl

        tool = self._tool()
        book = tmp_path / f"book{suffix}"
        workbook = openpyxl.Workbook()
        workbook.active["A1"] = "Grouped header"
        workbook.active.merge_cells("A1:C1")
        workbook.save(book)
        tool._resolve_data_file = lambda path: SimpleNamespace(resolved=book, display=path)
        tool._get_connector = Mock(side_effect=AssertionError("Spreadsheet inspection must not touch DuckDB"))

        result = tool.load_file_as_table(path=book.name, inspect_only=True, include=["merges"])

        assert result.success == 1
        assert result.result["sheet_details"][0]["merged_ranges"] == ["A1:C1"]
        tool._get_connector.assert_not_called()

    def test_csv_inspection_still_uses_the_exclusive_connection(self, tmp_path):
        """Formats inspected through SQL retain their existing connection lock."""
        import contextlib
        from types import SimpleNamespace

        tool = self._tool()
        source = tmp_path / "rows.csv"
        source.write_text("id\n1\n")
        tool._resolve_data_file = lambda path: SimpleNamespace(resolved=source, display=path)
        connection = Mock()
        connector = Mock()
        connector.exclusive_connection.return_value = contextlib.nullcontext(connection)
        tool._get_connector = Mock(return_value=connector)
        with patch("datus.tools.func_tool.database.inspect_file", return_value={"preview_columns": ["id"]}) as inspect:
            result = tool.load_file_as_table(path="rows.csv", inspect_only=True)

        assert result.success == 1
        connector.exclusive_connection.assert_called_once_with()
        assert inspect.call_args.kwargs["connection"] is connection

    def test_load_does_not_silently_ignore_inspection_options(self, tmp_path):
        """Reject inspection-only arguments before registering a SQL table."""
        from types import SimpleNamespace

        tool = self._tool()
        book = tmp_path / "book.xlsx"
        book.write_bytes(b"")
        tool._resolve_data_file = lambda path: SimpleNamespace(resolved=book, display=path)
        with patch("datus.tools.func_tool.database.load_file") as load:
            result = tool.load_file_as_table(path="book.xlsx", range="A1:B2")
        assert result.success == 0
        assert "inspect_only=true" in result.error
        assert "register" in result.error.lower()
        assert "omit" in result.error.lower()
        load.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("override, expected_seconds", [(None, 0.03), (1, 1)])
async def test_registered_sql_timeout_is_structured_and_late_worker_cannot_replace_it(
    monkeypatch, override, expected_seconds
):
    """Exercise the real sync invoker; timing out must not wait for its worker."""
    import asyncio
    import threading
    from types import SimpleNamespace

    monkeypatch.setattr("datus.tools.func_tool.database.SQL_TOOL_TIMEOUT_SECONDS", 0.03)
    monkeypatch.setenv("DATUS_SQL_TOOL_MAX_TIMEOUT_SECONDS", "300")
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class SlowDatabaseTool(DBFuncTool):
        def __init__(self):
            self.agent_config = SimpleNamespace(sql_read_only=False)
            self._read_only = False
            self._primary_connector = SimpleNamespace(supports_query_timeout_override=True)

        def _excluded_tool_params(self):
            return set()

        @tool_contract(access="sql", direct_call=True)
        def execute_sql(self, sql: str) -> FuncToolResult:
            started.set()
            try:
                release.wait(timeout=3)
                return FuncToolResult(result={"rows": [1]})
            finally:
                finished.set()

    db = SlowDatabaseTool()
    tool = db.to_function_tool(db.execute_sql)
    context = SimpleNamespace()
    try:
        args = json.dumps({"sql": "SELECT 1", "timeout": override})
        result = await asyncio.wait_for(tool.on_invoke_tool(context, args), timeout=2)
        assert started.is_set()
        assert not release.is_set()
        assert result["success"] == 0
        assert result["result"] is None
        assert "timed out" in result["error"]
        assert f"{expected_seconds:g} seconds" in result["error"]
        if override is None:
            assert "Do not retry write statements without checking their outcome." in result["error"]
        else:
            assert "Check its outcome before retrying the query." in result["error"]
        assert context._datus_tool_status == "timeout"
        release.set()
        assert await asyncio.to_thread(finished.wait, 1)
        assert result["success"] == 0
    finally:
        release.set()


@pytest.mark.asyncio
async def test_registered_sql_preserves_real_failure_and_parent_cancellation():
    """Preserve driver failures and cancellation through the registered SQL invoker."""
    import asyncio
    from types import SimpleNamespace

    class AsyncDatabaseTool(DBFuncTool):
        def __init__(self):
            self.agent_config = SimpleNamespace(sql_read_only=False)
            self._read_only = False
            self._primary_connector = SimpleNamespace(supports_query_timeout_override=True)
            self.wait = False
            self.raise_timeout = False
            self.started = asyncio.Event()

        def _excluded_tool_params(self):
            return set()

        @tool_contract(access="sql", direct_call=True)
        async def execute_sql(self, sql: str) -> FuncToolResult:
            self.started.set()
            if self.wait:
                await asyncio.Event().wait()
            if self.raise_timeout:
                raise TimeoutError("driver read timed out")
            return FuncToolResult(success=0, error="Unknown column 'join_key' in 'on clause'")

    db = AsyncDatabaseTool()
    tool = db.to_function_tool(db.execute_sql)
    result = await tool.on_invoke_tool(None, '{"sql":"SELECT missing"}')
    assert result["success"] == 0
    assert result["error"] == "Unknown column 'join_key' in 'on clause'"
    db.raise_timeout = True
    with pytest.raises(TimeoutError, match="driver read timed out"):
        await tool.on_invoke_tool(None, '{"sql":"SELECT 1"}')
    db.wait = True
    db.started.clear()
    pending = asyncio.create_task(tool.on_invoke_tool(None, '{"sql":"SELECT 1"}'))
    await db.started.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending


def test_uncompressed_policy_read_never_resolves_model(tmp_path):
    from datus.tools.db_tools.config import SQLiteConfig
    from datus.tools.db_tools.sqlite_connector import SQLiteConnector
    from datus.tools.read_observer import observe_reads
    from datus.utils.exceptions import ErrorCode

    config = _mock_agent_config()
    config.active_model.side_effect = DatusException(ErrorCode.MODEL_NOT_SELECTED)
    connector = SQLiteConnector(SQLiteConfig(db_path=str(tmp_path / "read.sqlite")))
    with (
        patch("datus.tools.func_tool.database.SchemaWithValueRAG"),
        patch("datus.tools.func_tool.database.SemanticDatasetRAG"),
    ):
        tool = DBFuncTool(connector, agent_config=config)
    observed = []
    with observe_reads(observed.append):
        result = tool.execute_read_enforced("SELECT 1 AS n", connector)
    assert result.success is True
    assert result.sql_return == [{"n": 1}]
    assert [event.phase for event in observed] == ["before_sql", "after_sql"]
    # A result preview is sized without a model too.
    assert tool.compressor.compress(result.sql_return)["compressed_data"]
    config.active_model.assert_not_called()


def test_same_datasource_argument_keeps_the_turn_database():
    manager = Mock(spec=DBManager)
    manager.get_conn.side_effect = lambda ds, database: SimpleNamespace(database_name=database)
    tool = DBFuncTool.__new__(DBFuncTool)
    tool._db_manager = manager
    tool._default_datasource = "warehouse"
    tool._default_database = "selected"
    tool._connector_cache = OrderedDict()
    tool._connector_cache_size = 8
    assert tool._get_connector("warehouse").database_name == "selected"
    assert tool._get_connector("other").database_name == ""


def test_persisted_artifact_binding_keeps_original_database_after_the_turn_switches(tmp_path):
    import sqlite3

    for name, marker in [("a", "original"), ("b", "current")]:
        with sqlite3.connect(tmp_path / f"{name}.sqlite") as conn:
            conn.execute("CREATE TABLE marker(value TEXT)")
            conn.execute("INSERT INTO marker VALUES (?)", (marker,))
    configured = DbConfig(type="sqlite", path_pattern=str(tmp_path / "*.sqlite"))
    manager = DBManager({"warehouse": configured})
    tool = DBFuncTool.__new__(DBFuncTool)
    tool._db_manager = manager
    tool._default_datasource = "warehouse"
    tool._default_database = "b"
    tool._execution_context = {"datasource": "warehouse", "database": "b"}
    tool._connector_cache = OrderedDict()
    tool._connector_cache_size = 8
    current = tool._get_connector("warehouse")
    assert current.execute_query("SELECT value FROM marker", result_format="list").sql_return[0]["value"] == "current"
    persisted = tool.connector_for_execution_context({"datasource": "warehouse", "database": "a"})
    assert (
        persisted.execute_query("SELECT value FROM marker", result_format="list").sql_return[0]["value"] == "original"
    )
    assert tool._get_connector("warehouse") is current
    tool.close()
    manager.close()


@pytest.mark.parametrize("dialect, expected_db", [("trino", ""), ("postgresql", "sales")])
def test_persisted_artifact_replays_legacy_trino_schema(dialect, expected_db, monkeypatch):
    manager = DBManager({"warehouse": DbConfig(type=dialect, catalog="iceberg")})
    # Capture the configuration at the adapter boundary after DBManager resolves the saved coordinates.
    build = Mock(return_value=Mock())
    monkeypatch.setattr(manager, "_build_conn", build)
    tool = DBFuncTool.__new__(DBFuncTool)
    tool._db_manager = manager
    saved = {"datasource": "warehouse", "catalog": "iceberg", "database": "sales", "schema": "sales"}
    try:
        tool.connector_for_execution_context(saved)
        config = build.call_args.args[0]
        assert (config.catalog, config.database or "", config.schema) == ("iceberg", expected_db, "sales")
    finally:
        tool.close()
        manager.close()


@pytest.mark.parametrize("schema", ["finance", ""])
def test_persisted_trino_artifact_rejects_ambiguous_database(schema, monkeypatch):
    manager = DBManager({"warehouse": DbConfig(type="trino")})
    build = Mock()
    monkeypatch.setattr(manager, "_build_conn", build)
    tool = DBFuncTool.__new__(DBFuncTool)
    tool._db_manager = manager
    try:
        with pytest.raises(ValueError, match="saved Trino"):
            tool.connector_for_execution_context({"datasource": "warehouse", "database": "sales", "schema": schema})
        build.assert_not_called()
    finally:
        tool.close()
        manager.close()


class TestDatasourceIdentity:
    """Expose configured physical coordinates without returning credential-bearing fields."""

    @pytest.mark.parametrize("as_mapping", [False, True])
    def test_returns_only_public_configured_coordinates(self, as_mapping):
        """Dataclass and mapping configurations expose the same strict allowlist."""
        config = DbConfig(
            type="postgresql",
            host="warehouse.example.test",
            port="5432",
            database="analytics",
            schema="sales",
            catalog="sales_catalog",
            account="warehouse_account",
            username="private-user",
            password="private-password",
            uri="postgres://private-user:private-password@host/db",
            private_key_file="private-key",
            extra={"api_key": "private-api-key"},
        )
        value = config.to_dict() if as_mapping else config
        tool = object.__new__(DBFuncTool)
        tool.agent_config = SimpleNamespace(current_db_configs=lambda: {"warehouse": value})
        tool._default_datasource = "warehouse"

        result = tool.get_datasource_identity()

        assert result.success == 1
        assert result.result["identity_status"] == "unresolved"
        assert result.result["identity"] == {}
        assert result.result["configured_identity"] == {
            "type": "postgresql",
            "host": "warehouse.example.test",
            "port": "5432",
            "database": "analytics",
            "schema": "sales",
            "catalog": "sales_catalog",
            "account": "warehouse_account",
        }

    def test_unknown_requested_source_does_not_fall_back(self):
        """An explicit unknown name must never resolve to the default connection."""
        tool = object.__new__(DBFuncTool)
        tool.agent_config = SimpleNamespace(current_db_configs=lambda: {"warehouse": DbConfig(type="postgresql")})
        tool._default_datasource = "warehouse"
        result = tool.get_datasource_identity("missing")
        assert result.success == 0
        assert result.result is None

    def test_no_configuration_is_reported_as_unavailable(self):
        """A connector without authoritative config cannot fabricate physical identity."""
        tool = object.__new__(DBFuncTool)
        tool.agent_config = None
        tool._default_datasource = "warehouse"
        result = tool.get_datasource_identity()
        assert result.success == 0
        assert result.result is None

    @pytest.mark.parametrize(
        "host", ["postgres://user:secret@host/db", "https://host?token=secret", "user:secret", "bad..host", "999.1.1.1"]
    )
    def test_credential_bearing_host_is_not_exposed(self, host):
        """Reject URLs in endpoint fields instead of leaking embedded credentials."""
        tool = object.__new__(DBFuncTool)
        tool.agent_config = SimpleNamespace(
            current_db_configs=lambda: {"warehouse": DbConfig(type="postgresql", host=host)}
        )
        tool._default_datasource = "warehouse"
        result = tool.get_datasource_identity()
        assert result.success == 1
        assert result.result["configured_identity"] == {"type": "postgresql"}
        assert result.result["identity"] == {}
        assert result.result["identity_status"] == "unresolved"

    def test_config_failure_does_not_expose_exception_credentials(self):
        """A configuration-loader failure must not return its private diagnostic text."""

        def fail():
            """Emulate a loader diagnostic containing a private connection URI."""
            raise ValueError("postgres://private-user:private-password@host/db")

        tool = object.__new__(DBFuncTool)
        tool.agent_config = SimpleNamespace(current_db_configs=fail)
        tool._default_datasource = "warehouse"
        result = tool.get_datasource_identity()
        assert result.success == 0
        assert result.error == "Configured datasource identity is unavailable"
        assert result.result is None

    @pytest.mark.parametrize("port", ["-1", "65536", "private-password", True])
    def test_invalid_port_is_not_returned_as_identity(self, port):
        """Malformed endpoint coordinates remain unknown rather than becoming evidence."""
        tool = object.__new__(DBFuncTool)
        tool.agent_config = SimpleNamespace(
            current_db_configs=lambda: {"warehouse": {"type": "postgresql", "port": port}}
        )
        tool._default_datasource = "warehouse"
        result = tool.get_datasource_identity()
        assert result.success == 1
        assert result.result["configured_identity"] == {"type": "postgresql"}
        assert result.result["identity"] == {}
        assert result.result["identity_status"] == "unresolved"

    @pytest.mark.parametrize(
        "host", ["localhost", "warehouse.example.test", "127.0.0.1", "::1", "[2001:db8::1]", "2001:db8::1"]
    )
    def test_effective_runtime_coordinates_override_configuration(self, host):
        """The constructed adapter and selected database, not configured defaults, identify the target."""
        tool = object.__new__(DBFuncTool)
        tool.agent_config = SimpleNamespace(
            current_db_configs=lambda: {
                "warehouse": DbConfig(
                    type="postgresql",
                    host="configured.example",
                    database="configured",
                    uri="postgres://user:secret@uri-host/uri-db",
                    extra={"host": host},
                )
            }
        )
        tool._default_datasource = "warehouse"
        tool._get_connector = lambda _: SimpleNamespace(
            dialect="postgresql",
            host=host,
            port=5544,
            database_name="selected",
            schema_name="runtime_schema",
            catalog_name="runtime_catalog",
        )
        result = tool.get_datasource_identity()
        assert result.result["identity_status"] == "resolved"
        assert result.result["identity"] == {
            "type": "postgresql",
            "host": host,
            "port": 5544,
            "database": "selected",
            "schema": "runtime_schema",
            "catalog": "runtime_catalog",
        }
        assert result.result["configured_identity"]["host"] == "configured.example"
        assert result.result["execution_context"]["database"] == "selected"
        assert "secret" not in json.dumps(result.result)

    def test_empty_database_is_omitted(self):
        """An absent database is not fabricated from the datasource display name."""
        tool = object.__new__(DBFuncTool)
        tool.agent_config = SimpleNamespace(
            current_db_configs=lambda: {"warehouse": DbConfig(type="postgresql", database="")}
        )
        tool._default_datasource = "warehouse"
        tool._get_connector = lambda _: SimpleNamespace(
            dialect="postgresql", host="localhost", port=5432, database_name=""
        )
        result = tool.get_datasource_identity()
        assert "database" not in result.result["configured_identity"]
        assert "database" not in result.result["identity"]
        assert result.result["identity_status"] == "unresolved"

    def test_effective_inspection_failure_never_uses_configured_match(self):
        """A failed runtime inspection stays unresolved and does not leak its error URI."""

        def fail(_):
            """Emulate an adapter failure with a private diagnostic."""
            raise ValueError("postgres://private-user:private-password@host/db")

        tool = object.__new__(DBFuncTool)
        tool.agent_config = SimpleNamespace(
            current_db_configs=lambda: {
                "warehouse": DbConfig(type="postgresql", host="configured.example", database="analytics")
            }
        )
        tool._default_datasource = "warehouse"
        tool._get_connector = fail
        result = tool.get_datasource_identity()
        assert result.result["identity"] == {}
        assert result.result["identity_status"] == "unresolved"
        assert "private-password" not in json.dumps(result.result)

    def test_glob_identity_reports_selected_sqlite_file(self, tmp_path):
        """Native SQLite metadata identifies the selected glob file rather than its default sibling."""
        import sqlite3

        for name in ["a", "b"]:
            with sqlite3.connect(tmp_path / f"{name}.sqlite") as db:
                db.execute("CREATE TABLE marker(value TEXT)")
        configured = DbConfig(type="sqlite", path_pattern=str(tmp_path / "*.sqlite"))
        manager = DBManager({"warehouse": configured})
        tool = object.__new__(DBFuncTool)
        tool.agent_config = SimpleNamespace(current_db_configs=lambda: {"warehouse": configured})
        tool._db_manager = manager
        tool._default_datasource = "warehouse"
        tool._default_database = "b"
        tool._execution_context = {"datasource": "warehouse", "database": "b"}
        tool._connector_cache = OrderedDict()
        tool._connector_cache_size = 8
        try:
            result = tool.get_datasource_identity()
            assert result.result["identity_status"] == "resolved"
            assert result.result["identity"]["path"] == str((tmp_path / "b.sqlite").resolve())
            assert result.result["execution_context"]["database"] == "b"
        finally:
            tool.close()
            manager.close()

    def test_attached_duckdb_identity_reports_selected_catalog_file(self, tmp_path):
        """A selected attached DuckDB catalogue must not inherit the primary file's identity."""
        from datus.tools.db_tools.config import DuckDBConfig
        from datus.tools.db_tools.duckdb_connector import DuckdbConnector

        primary, attached = tmp_path / "primary.duckdb", tmp_path / "attached.duckdb"
        connector = DuckdbConnector(DuckDBConfig(db_path=str(primary), enable_external_access=True))
        connector.connect()
        connector.connection.execute("ATTACH '" + str(attached).replace("'", "''") + "' AS selected")
        connector.database_name = "selected"
        tool = object.__new__(DBFuncTool)
        tool.agent_config = SimpleNamespace(
            current_db_configs=lambda: {"warehouse": DbConfig(type="duckdb", uri=str(primary))}
        )
        tool._default_datasource = "warehouse"
        tool._get_connector = lambda _: connector
        try:
            result = tool.get_datasource_identity()
            assert result.result["identity_status"] == "resolved"
            assert result.result["identity"]["path"] == str(attached.resolve())
            assert result.result["execution_context"]["database"] == "selected"
        finally:
            connector.close()

    def test_host_credential_content_cannot_escape_in_identity(self):
        """A colon pair mistaken for a hostname must not disclose credential text."""
        tool = object.__new__(DBFuncTool)
        tool.agent_config = SimpleNamespace(
            current_db_configs=lambda: {"warehouse": DbConfig(type="postgresql", host="user:private-secret")}
        )
        tool._default_datasource = "warehouse"
        result = tool.get_datasource_identity()
        assert "private-secret" not in json.dumps(result.result)

    def test_unavailable_file_metadata_does_not_guess_the_configured_path(self):
        """An unavailable native inspector keeps file identity unresolved."""
        tool = object.__new__(DBFuncTool)
        tool.agent_config = SimpleNamespace(
            current_db_configs=lambda: {"warehouse": DbConfig(type="sqlite", uri="/configured/first.sqlite")}
        )
        tool._default_datasource = "warehouse"
        tool._get_connector = lambda _: SimpleNamespace(
            dialect="sqlite",
            database_name="selected",
            db_path="/configured/first.sqlite",
            execute_query=lambda *args, **kwargs: FuncToolResult(success=0, error="Unavailable"),
        )
        result = tool.get_datasource_identity()
        assert "path" not in result.result["identity"]
        assert result.result["identity_status"] == "unresolved"


@pytest.mark.ci
class TestDatasourceTableScopes:
    """Mixed dialect scopes must follow the routed source and never OR across sources."""

    @pytest.fixture(params=["sr", "mysql", "pg"])
    def scoped_tool(self, request):
        """Build a mixed-dialect tool whose configured default is independent of the project default."""
        from datus.schemas.agent_models import SubAgentConfig

        connectors = {
            "sr": Mock(dialect="starrocks", catalog_name="default_catalog", database_name="analytics", schema_name=""),
            "mysql": Mock(dialect="mysql", catalog_name="", database_name="sales", schema_name=""),
            "pg": Mock(dialect="postgresql", catalog_name="", database_name="warehouse", schema_name="public"),
            "unrelated": Mock(dialect="mysql", catalog_name="", database_name="private", schema_name=""),
        }
        # Mock connectors must declare their namespace contract without relying
        # on optional adapters being installed in the test environment.
        capabilities = {
            "sr": {"catalog", "database"},
            "mysql": {"database"},
            "pg": {"database", "schema"},
            "unrelated": {"database"},
        }
        for source, connector in connectors.items():
            connector.get_effective_capabilities.return_value = capabilities[source]
        scopes = {"sr": "default_catalog.analytics.*", "mysql": "sales.*", "pg": "warehouse.reporting.*"}
        config = _mock_agent_config(current_datasource="unrelated", project_name="scope-test")
        config.current_db_configs.return_value = {
            name: DbConfig(type=connector.dialect) for name, connector in connectors.items()
        }
        config.sub_agent_config.return_value = SubAgentConfig(
            scoped_context={
                "datasource": request.param,
                "tables": scopes[request.param],
                "tables_by_datasource": scopes,
            }
        )
        manager = Mock(spec=DBManager)
        manager.get_conn.side_effect = lambda name, *args, **kwargs: connectors[name]
        with (
            patch("datus.tools.func_tool.database.metadata_fts_enabled", return_value=False),
            patch("datus.tools.func_tool.database.SchemaWithValueRAG") as rag,
            patch("datus.tools.func_tool.database.SemanticDatasetRAG") as semantic,
        ):
            rag.return_value.schema_store.table_size.return_value = 0
            semantic.return_value.get_size.return_value = 0
            tool = DBFuncTool(manager, agent_config=config, sub_agent_name="ask_dashboard")
        return tool, connectors

    @pytest.mark.parametrize(
        ("source", "allowed", "denied"),
        [
            ("sr", "default_catalog.analytics.orders", "default_catalog.other.orders"),
            ("mysql", "sales.orders", "analytics.orders"),
            ("pg", "warehouse.reporting.orders", "warehouse.public.orders"),
        ],
    )
    def test_sql_scopes_follow_each_sources_dialect(self, scoped_tool, source, allowed, denied):
        """Allow and deny SQL tables according to the routed source's own dialect."""
        tool, _ = scoped_tool
        connector = tool._get_connector(source)
        assert tool._check_sql_table_scope(f"SELECT * FROM {allowed}", connector) == []
        denied_tables = tool._check_sql_table_scope(f"SELECT * FROM {denied}", connector)
        assert denied_tables
        assert all(name.endswith("orders") for name in denied_tables)

    def test_show_columns_uses_the_routed_scope(self, scoped_tool):
        tool, _ = scoped_tool
        connector = tool._get_connector("mysql")
        assert tool._check_sql_table_scope("SHOW FULL FIELDS FROM orders IN sales", connector) == []
        assert tool._check_sql_table_scope("SHOW COLUMNS FROM orders FROM analytics", connector) == ["analytics.orders"]

    def test_secondary_metadata_uses_its_own_scope(self, scoped_tool):
        """Restrict secondary-source schema metadata using that source's grouped scope."""
        tool, connectors = scoped_tool
        connectors["pg"].get_schemas.return_value = ["reporting", "public"]
        result = tool.list_schemas(database="warehouse", datasource="pg")
        assert result.success == 1
        assert result.result == ["reporting"]

    def test_unlisted_source_is_refused(self, scoped_tool):
        """Reject connector selection for a source absent from the grouped scope."""
        tool, _ = scoped_tool
        with pytest.raises(DatusException, match="scoped context"):
            tool._get_connector("unrelated")

    def test_persisted_query_cannot_bypass_source_scope(self, scoped_tool):
        """Reject saved execution contexts that route outside the allowed source map."""
        tool, _ = scoped_tool
        with pytest.raises(DatusException, match="scoped context"):
            tool.connector_for_execution_context({"datasource": "unrelated", "database": "private"})


@pytest.mark.parametrize("sql", ["SHOW TABLES", "SHOW CREATE TABLE hr.salary", "PRAGMA table_list", "EXPLAIN ???"])
def test_no_table_scope_skips_sql_scope_analysis(sql):
    tool = DBFuncTool(Mock(dialect="sqlite"))
    assert tool._check_sql_table_scope(sql) == []


def test_additional_scope_restricts_metadata_even_with_a_wildcard_primary_scope():
    connector = Mock(dialect="sqlite", database_name="main")
    tool = DBFuncTool(connector, scoped_tables={"*"}, additional_scoped_tables={"main.orders"})
    assert tool._check_sql_table_scope("PRAGMA table_info(orders)") == []
    assert tool._check_sql_table_scope("PRAGMA table_info(salary)") == ["salary"]
    with pytest.raises(ValueError, match="list_tables.*describe_table"):
        tool._check_sql_table_scope("PRAGMA table_list")


@pytest.mark.ci
def test_malformed_source_scopes_cannot_degrade_into_an_unscoped_tool():
    """Reject invalid grouped-scope shapes instead of dropping the restriction."""
    tool = object.__new__(DBFuncTool)
    tool.agent_config = SimpleNamespace(
        sub_agent_config=lambda _: {
            "scoped_context": {"tables_by_datasource": {"sr": ["default_catalog.analytics.*"]}},
        }
    )
    with pytest.raises(DatusException, match="refusing unscoped"):
        tool._load_sub_agent_config("ask_dashboard")


@pytest.mark.ci
@pytest.mark.parametrize("scope", ["", "   ", ",\n,", ".", "..."])
def test_listed_datasource_without_parseable_patterns_is_rejected(scope):
    """A listed source with no usable table pattern must never grant all tables."""
    connector = Mock(dialect="mysql", database_name="sales", catalog_name="", schema_name="")
    tool = object.__new__(DBFuncTool)
    tool._tables_by_datasource = {"mysql": scope}
    tool._connector_datasources = {id(connector): "mysql"}
    tool._primary_connector = connector
    with pytest.raises(DatusException, match="scope"):
        tool._check_sql_table_scope("SELECT * FROM sales.private_orders", connector)


@pytest.mark.ci
def test_explicit_wildcard_grouped_scope_allows_tables():
    """An explicit wildcard remains the supported unrestricted grouped scope."""
    connector = Mock(dialect="mysql", database_name="sales", catalog_name="", schema_name="")
    tool = object.__new__(DBFuncTool)
    tool._tables_by_datasource = {"mysql": "*"}
    tool._connector_datasources = {id(connector): "mysql"}
    tool._primary_connector = connector
    assert tool._check_sql_table_scope("SELECT * FROM sales.orders", connector) == []


@pytest.mark.ci
@pytest.mark.parametrize("scoped_tables", [["orders"], ("sales.orders",)])
def test_grouped_scopes_cannot_replace_an_explicit_run_allowlist(scoped_tables):
    """Conflicting scope mechanisms must be rejected rather than widen the run's allowlist."""
    from datus.schemas.agent_models import SubAgentConfig

    config = _mock_agent_config(current_datasource="mysql")
    config.current_db_configs.return_value = {"mysql": DbConfig(type="mysql")}
    config.sub_agent_config.return_value = SubAgentConfig(
        scoped_context={"datasource": "mysql", "tables_by_datasource": {"mysql": "sales.*"}}
    )
    manager = Mock(spec=DBManager)
    manager.get_conn.return_value = Mock(dialect="mysql")
    with (
        patch("datus.tools.func_tool.database.metadata_fts_enabled", return_value=False),
        patch("datus.tools.func_tool.database.SchemaWithValueRAG"),
        patch("datus.tools.func_tool.database.SemanticDatasetRAG"),
        pytest.raises(DatusException, match="scoped_tables.*tables_by_datasource"),
    ):
        DBFuncTool(manager, agent_config=config, sub_agent_name="ask", scoped_tables=scoped_tables)


@pytest.mark.ci
class TestGlobDatabaseListingScopes:
    """File discovery is connection-free until a grouped scope requires filtering."""

    @pytest.fixture
    def tool(self):
        """Build an enumeration-only tool whose connector access fails visibly."""
        tool = object.__new__(DBFuncTool)
        config = DbConfig(type="sqlite", path_pattern="/data/*.sqlite", datasource_id="protected-id")
        tool._db_manager = Mock(spec=DBManager)
        tool.agent_config = SimpleNamespace(
            datasource_configs={"files": config},
            current_db_config=lambda _: config,
            list_databases=Mock(return_value=["sales", "private"]),
        )
        tool._is_multi_connector = True
        tool._datasources = ["files"]
        tool._default_datasource = "files"
        tool._tables_by_datasource = None
        tool._get_connector = Mock(side_effect=ConnectionError("connector unavailable"))
        return tool

    def test_unscoped_listing_does_not_open_connector(self, tool):
        """A glob discovery call must work even when no database can be opened."""
        result = tool.list_databases(datasource="files")
        assert result.success == 1
        assert result.result == ["sales", "private"]
        tool._get_connector.assert_not_called()

    @pytest.mark.parametrize("required", [True, False], ids=["missing-decision", "denied"])
    def test_unpaginated_listing_checks_impersonation_before_discovery(self, tool, required):
        from datus.tools.db_impersonation import db_impersonation_scope

        tool.agent_config.datasource_configs["files"].impersonation_required = required
        payload = None if required else impersonation_payload("denied", dialect="sqlite")
        with db_impersonation_scope(payload):
            result = tool.list_databases(datasource="files")

        assert result.success == 0 and result.result is None
        assert "Database impersonation refused" in result.error
        tool.agent_config.list_databases.assert_not_called()

    def test_grouped_listing_filters_databases(self, tool):
        """The grouped scope filters glob discoveries through the source's dialect."""
        connector = Mock(dialect="sqlite", catalog_name="", database_name="sales", schema_name="")
        tool._get_connector = Mock(return_value=connector)
        tool._primary_connector = connector
        tool._tables_by_datasource = {"files": "sales.*"}
        tool._connector_datasources = {id(connector): "files"}
        result = tool.list_databases(datasource="files")
        assert result.success == 1
        assert result.result == ["sales"]
        tool._get_connector.assert_called()

    @pytest.mark.parametrize("failure_stage", ["enumeration", "connector", "filter"])
    def test_glob_errors_return_failed_result(self, tool, failure_stage):
        """Discovery, connector, and scope errors use the public failure contract."""
        tool._tables_by_datasource = {"files": "sales.*"}
        tool._primary_connector = Mock(dialect="sqlite")
        if failure_stage == "enumeration":
            tool.agent_config.list_databases.side_effect = RuntimeError("discovery failed")
        elif failure_stage == "filter":
            tool._get_connector = Mock(return_value=tool._primary_connector)
            tool._database_matches_scope = Mock(side_effect=ValueError("invalid scope"))
        result = tool.list_databases(datasource="files")
        assert result.success == 0
        assert result.error


@pytest.mark.ci
@pytest.mark.parametrize("scope_failure", ["empty", "unlisted", "unbound"])
def test_read_validation_returns_scope_failures_before_explain(scope_failure):
    """Scope errors retain their text and SQL type and never reach EXPLAIN execution."""
    from datus.utils.constants import SQLType

    connector = Mock(dialect="mysql")
    tool = object.__new__(DBFuncTool)
    tool._primary_connector = connector
    tool._tables_by_datasource = {"mysql": ""}
    tool._connector_datasources = {id(connector): "mysql"}
    if scope_failure == "unlisted":
        tool._tables_by_datasource = {"other": "*"}
    elif scope_failure == "unbound":
        tool._connector_datasources = {}
    sql = "SELECT * FROM sales.orders"
    with pytest.raises(DatusException) as scope_error:
        tool._check_sql_table_scope(sql, connector)
    expected_error = str(scope_error.value)

    failure, sql_type = tool._validate_read_sql(sql, connector)
    assert failure.success == 0
    assert failure.error == expected_error
    assert sql_type == SQLType.SELECT

    guard_failure = tool.guard_estimated_rows(sql, connector)
    assert guard_failure.success == 0
    assert guard_failure.error == expected_error
    connector.execute_query.assert_not_called()


class TestMetadataVisibility:
    @pytest.fixture
    def protected(self, monkeypatch):
        connector = Mock(dialect="duckdb", database_name="warehouse", schema_name="main", catalog_name="")
        connector.get_current_context.return_value = {}
        connector.quote_identifier.side_effect = lambda part: '"' + part.replace('"', '""') + '"'
        connector.get_tables.return_value = ["warehouse.main.grants", "warehouse.main.orders"]
        connector.get_views.return_value = ["warehouse.main.sales"]
        connector.get_materialized_views.return_value = ["warehouse.main.daily"]

        def visible(candidates):
            return [
                bool(row["table"]) and (row["table"] != "grants" or row["database"] == "other") for row in candidates
            ]

        bound = SimpleNamespace(
            metadata_fingerprint="a" * 64,
            metadata_visibility=Mock(side_effect=visible),
            check_metadata_inspection=Mock(return_value=None),
        )
        provider = SimpleNamespace(
            supports_metadata_visibility=True,
            validate_context=lambda context: SimpleNamespace(allowed=True),
            requires_metadata_filtering=Mock(return_value=True),
            bind_read=Mock(return_value=bound),
        )
        monkeypatch.setattr(
            "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
            lambda active: {"sql-policy": lambda profile: provider},
        )
        tool = DBFuncTool(
            connector, agent_config=_mock_agent_config(), default_datasource="sales", initialize_metadata=False
        )
        return tool, connector, bound, provider

    def test_resume_binds_the_original_secondary_datasource(self, protected):
        original, connector, _, provider = protected
        config = original.agent_config
        config.current_db_configs.return_value = {"primary": DbConfig(type="sqlite"), "sales": DbConfig(type="duckdb")}
        manager = Mock(spec=DBManager)
        primary = Mock(dialect="sqlite")
        manager.get_conn.side_effect = lambda source, *args, **kwargs: connector if source == "sales" else primary
        tool = DBFuncTool(manager, agent_config=config, default_datasource="primary", initialize_metadata=False)
        first = tool.list_tables(datasource="sales", page_size=1)
        assert first.success == 1, first.error
        provider.bind_read.reset_mock()
        tail = tool.list_tables(snapshot_id=first.result["extra"]["snapshot_id"], offset=1)
        assert tail.success == 1, tail.error
        provider.bind_read.assert_called_once()
        context = provider.bind_read.call_args.kwargs["read_context"]
        assert context.connector is connector and context.datasource == "sales"

    def test_sqlite_file_label_is_not_an_attachment(self, protected):
        from datus.tools.db_tools.config import SQLiteConfig

        tool, connector, bound, _ = protected
        connector.dialect = "sqlite"
        connector.config = SQLiteConfig(db_path="warehouse.db")
        connector.get_tables.return_value = ["grants", "sales.orders"]
        result = tool.list_tables(database="warehouse", include_views=False)
        assert result.result == [{"type": "table", "qualified_name": "sales.orders"}]
        candidates = bound.metadata_visibility.call_args.args[0]
        assert [(item["database"], item["table"]) for item in candidates] == [
            ("main", "grants"),
            ("main", "sales.orders"),
        ]

    def test_unfiltered_snapshot_still_validates_and_only_binds_when_policy_activates(self, protected):
        tool, connector, _, provider = protected
        provider.requires_metadata_filtering.return_value = False
        first = tool.list_tables(page_size=1)
        snapshot = first.result["extra"]["snapshot_id"]
        with patch.object(tool, "_get_connector", side_effect=AssertionError("unexpected live connection")):
            page = tool.list_tables(snapshot_id=snapshot, offset=1)
            assert page.success == 1 and page.result["total"] == 4
        provider.bind_read.assert_not_called()
        provider.requires_metadata_filtering.return_value = True
        assert tool.list_tables(snapshot_id=snapshot).success == 0
        connector.get_tables.assert_called_once()

    def test_filters_all_types_before_paging_and_revalidates_on_resume(self, protected):
        tool, connector, bound, provider = protected
        connector.get_views.return_value.append("warehouse.main.grants")
        connector.get_materialized_views.return_value.append("warehouse.main.grants")
        first = tool.list_tables(page_size=1)
        assert first.success == 1, first.error
        page = first.result
        assert page["total"] == 3
        snapshot = page["extra"]["snapshot_id"]
        tail = tool.list_tables(snapshot_id=snapshot, offset=1)
        assert tail.success == 1, tail.error
        assert [row["qualified_name"] for row in page["items"] + tail.result["items"]] == [
            "warehouse.main.daily",
            "warehouse.main.orders",
            "warehouse.main.sales",
        ]
        bound.metadata_fingerprint = "b" * 64
        assert tool.list_tables(snapshot_id=snapshot, offset=1).success == 0
        bound.metadata_fingerprint = "a" * 64
        provider.requires_metadata_filtering.side_effect = ValueError("invalid context")
        assert tool.list_tables(snapshot_id=snapshot).success == 0
        connector.get_tables.assert_called_once()

    @pytest.mark.parametrize(
        "dialect, database, schema, names, expected",
        [
            ("duckdb", "", "main", ["warehouse.grants", "other.grants"], [("warehouse", "main"), ("other", "main")]),
            ("duckdb", "warehouse", "", ["main.grants"], [("warehouse", "main")]),
            ("sqlite", "", "", ["main.grants", "other.grants"], [("main", ""), ("other", "")]),
        ],
    )
    def test_listing_coordinates(self, protected, dialect, database, schema, names, expected):
        tool, connector, bound, _ = protected
        connector.dialect = dialect
        connector.get_tables.return_value = names
        result = tool.list_tables(database=database, schema_name=schema, include_views=False)
        assert result.success == 1, result.error
        candidates = bound.metadata_visibility.call_args.args[0]
        assert [(c["database"], c["schema"], c["table"]) for c in candidates] == [
            (db, sch, "grants") for db, sch in expected
        ]
        assert [row["qualified_name"] for row in result.result] == [n for n in names if n.startswith("other.")]

    @pytest.mark.parametrize(
        "dialect, levels, pin, prefix, expected",
        [
            ("postgresql", {"database", "schema"}, {"schema_name": "public"}, "warehouse", ("", "warehouse", "public")),
            ("snowflake", {"database", "schema"}, {"schema_name": "public"}, "warehouse", ("", "warehouse", "public")),
            ("starrocks", {"catalog", "database"}, {"catalog": "lake"}, "sales", ("lake", "sales", "")),
            ("doris", {"catalog", "database"}, {}, "sales", ("", "sales", "")),
            ("trino", {"catalog", "schema"}, {"schema_name": "public"}, "lake", ("lake", "", "public")),
            ("databricks", {"catalog", "schema"}, {"schema_name": "public"}, "lake.public", ("lake", "", "public")),
            ("mssql", {"database", "schema"}, {"schema_name": "dbo"}, "warehouse.dbo", ("", "warehouse", "dbo")),
        ],
    )
    def test_listing_respects_pinned_levels_and_physical_case(self, protected, dialect, levels, pin, prefix, expected):
        tool, connector, bound, _ = protected
        connector.dialect = dialect
        connector.get_effective_capabilities.return_value = levels
        connector.get_tables.return_value = [f"{prefix}.grants", f"{prefix}.Orders"]
        catalog, database, schema = expected
        hidden = dict(catalog=catalog, database=database, schema=schema, table="grants")
        bound.metadata_visibility.side_effect = lambda rows: [row != hidden for row in rows]
        result = tool.list_tables(**pin, include_views=False)
        assert result.result == [{"type": "table", "qualified_name": f"{prefix}.Orders"}]
        bound.metadata_visibility.assert_called_once_with([hidden, {**hidden, "table": "Orders"}])

    def test_ddl_refuses_ambiguous_attached_duckdb_tables(self, protected):
        from datus.tools.db_tools.config import DuckDBConfig
        from datus.tools.db_tools.duckdb_connector import DuckdbConnector

        original, _, bound, _ = protected
        connector = DuckdbConnector(DuckDBConfig(db_path=":memory:"))
        try:
            connector.connect()
            connector.connection.execute("CREATE TABLE grants (business_id INT)")
            connector.connection.execute("ATTACH ':memory:' AS audit")
            connector.connection.execute("CREATE TABLE audit.grants (private_principal VARCHAR)")
            tool = DBFuncTool(
                connector, agent_config=original.agent_config, default_datasource="sales", initialize_metadata=False
            )
            result = tool.get_table_ddl("grants")
            assert result.success == 0 and not result.result
            assert "private_principal" not in result.error
            allowed = tool.get_table_ddl("memory.main.grants")
            assert allowed.success == 1 and "business_id" in allowed.result["definition"]
            bound.check_metadata_inspection.assert_called_with('"memory"."main"."grants"')
        finally:
            connector.close()

    def test_ddl_uses_provider_identity_for_an_implicit_database(self, protected):
        tool, connector, bound, _ = protected
        connector.database_name = ""
        row = {"database_name": "memory", "schema_name": "main", "table_name": "Orders", "definition": "business"}
        connector.get_tables_with_ddl.return_value = [row]
        bound.context_json = "{}"

        def resolve(name, context):
            database = "audit" if name.startswith('"audit".') else "memory"
            return json.dumps({"object": {"database": database, "schema": "main", "table": "orders"}})

        bound.resolve_source = resolve
        assert tool.get_table_ddl("Orders").result == row
        connector.get_tables_with_ddl.return_value = [{**row, "database_name": "audit", "definition": "private"}]
        denied = tool.get_table_ddl("Orders")
        assert denied.success == 0 and not denied.result

    @pytest.mark.parametrize("returned", [{"database_name": "audit"}, {"table_name": "grants"}, {"schema_name": ""}])
    def test_ddl_rejects_a_single_mismatched_object(self, protected, returned):
        tool, connector, _, _ = protected
        connector.get_tables_with_ddl.return_value = [
            {
                "database_name": "warehouse",
                "schema_name": "main",
                "table_name": "orders",
                "definition": "private",
                **returned,
            }
        ]
        result = tool.get_table_ddl("warehouse.main.orders")
        assert result.success == 0 and not result.result and "private" not in result.error

    @pytest.mark.parametrize("method", ["describe_table", "get_table_ddl"])
    def test_inspection_precedes_connector_and_semantic_reads(self, protected, method):
        tool, connector, bound, _ = protected
        tool._get_table_semantic_projection = Mock(return_value={})
        connector.get_schema.return_value = [{"name": "id", "type": "int"}]
        connector.get_tables_with_ddl.return_value = [
            {
                "database_name": "warehouse",
                "schema_name": "main",
                "table_name": "orders",
                "definition": "CREATE TABLE orders(id INT)",
            }
        ]
        inspect = getattr(tool, method)
        bound.check_metadata_inspection.side_effect = ValueError("private mapping schema")
        for table, quoted in (("grants", '"grants"'), ('"grant.view"', '"grant.view"')):
            result = inspect(table, schema_name="Sales")
            assert result.success == 0 and not result.result
            assert "private" not in result.error and table not in result.error
            bound.check_metadata_inspection.assert_called_with(f'"warehouse"."Sales".{quoted}')
        connector.get_schema.assert_not_called()
        connector.get_tables_with_ddl.assert_not_called()
        tool._get_table_semantic_projection.assert_not_called()
        bound.check_metadata_inspection.side_effect = None
        result = inspect("orders")
        assert result.success == 1, result.error
        bound.check_metadata_inspection.assert_called_with('"warehouse"."main"."orders"')

    def test_search_cannot_route_a_protected_index_through_an_unrestricted_source(self, protected, monkeypatch):
        import pyarrow as pa

        original, connector, _, provider = protected
        config = original.agent_config
        config.current_db_configs.return_value = {name: DbConfig(type="duckdb") for name in ("A", "B")}
        manager = Mock(spec=DBManager)
        other = Mock(dialect="duckdb", database_name="warehouse")
        manager.get_conn.side_effect = lambda source, *args, **kwargs: connector if source == "A" else other
        tool = DBFuncTool(manager, agent_config=config, default_datasource="A", initialize_metadata=False)
        provider.requires_metadata_filtering.side_effect = lambda context, datasource: datasource == "A"
        monkeypatch.setattr("datus.tools.func_tool.database.metadata_fts_enabled", lambda _: False)
        tool.has_schema = True
        tool.schema_rag = Mock(datasource_id="A")
        row = dict(
            catalog_name="", database_name="warehouse", schema_name="main", table_name="grants", table_type="table"
        )
        tool.schema_rag.search_similar.return_value = (
            pa.Table.from_pylist([row]),
            pa.Table.from_pylist([{**row, "sample_rows": '["private"]'}]),
        )
        denied = tool.search_table("sales", database="warehouse", datasource="B")
        assert denied.success == 0 and not denied.result
        tool.schema_rag.search_similar.assert_not_called()
        assert tool.search_table("sales", database="warehouse", datasource="A").result == {"metadata": []}

    @pytest.mark.parametrize("fts", [True, False])
    def test_search_redacts_cached_samples_except_for_known_tables(self, protected, monkeypatch, fts):
        import pyarrow as pa

        tool, _, _, _ = protected
        monkeypatch.setattr("datus.tools.func_tool.database.metadata_fts_enabled", lambda _: fts)
        tool.has_schema = True
        tool.schema_rag = Mock(datasource_id="sales")
        rows = [
            dict(catalog_name="", database_name="warehouse", schema_name="main", table_name=name, table_type=kind)
            for name, kind in [
                ("grant_view", "view"),
                ("rollup", "materialized_view"),
                ("legacy", ""),
                ("orders", "table"),
            ]
        ]
        metadata = pa.Table.from_pylist(rows)
        samples = pa.Table.from_pylist(
            [{**row, "sample_rows": '["private"]' if row["table_name"] != "orders" else "[1]"} for row in rows]
            # An unknown sample type must not shadow an actual table's sample.
            + [
                {**rows[-1], "table_type": "", "sample_rows": '["private"]'},
                {**rows[-2], "table_type": "table", "sample_rows": '["private"]'},
            ]
        )
        tool.schema_rag.search_table.return_value = metadata
        tool.schema_rag.sample_rows_for_search_results.return_value = samples
        tool.schema_rag.search_similar.return_value = metadata, samples
        result = tool.search_table("sales")
        assert result.result["metadata"] == [
            {"table_name": "warehouse.main.grant_view"},
            {"table_name": "warehouse.main.rollup"},
            {"table_name": "warehouse.main.legacy"},
            {"table_name": "warehouse.main.orders", "sample_rows": [1]},
        ]

    @pytest.mark.parametrize("fts", [True, False])
    @pytest.mark.parametrize(
        "dialect, db_name, business", [("duckdb", "sales-west", "orders"), ("postgresql", "warehouse", "Orders")]
    )
    def test_search_excludes_hidden_and_ambiguous_rows_before_enrichment(
        self, protected, monkeypatch, fts, dialect, db_name, business
    ):
        import pyarrow as pa

        tool, connector, bound, _ = protected
        connector.dialect = dialect
        monkeypatch.setattr("datus.tools.func_tool.database.metadata_fts_enabled", lambda _: fts)
        tool.has_schema = True
        tool.schema_rag = Mock()
        tool._semantic_description_for_row = Mock(side_effect=lambda row: row["table_name"] + " details")
        rows = [
            dict(
                catalog_name="",
                database_name=db,
                schema_name=schema,
                table_name=name,
                table_type="table",
                identifier=".".join(part for part in (db, schema, name) if part),
            )
            for db, schema, name in [
                ("warehouse", "main", "grants"),
                ("", "", "grants"),
                (db_name, "main", business),
                (db_name, "main", ""),
            ]
        ]
        metadata = pa.Table.from_pylist(rows)
        samples = pa.Table.from_pylist([{**row, "sample_rows": json.dumps([row["table_name"]])} for row in rows])
        tool.schema_rag.search_table.return_value = metadata
        tool.schema_rag.sample_rows_for_search_results.return_value = samples
        tool.schema_rag.search_similar.return_value = metadata, samples
        result = tool.search_table("sales")
        assert result.success == 1, result.error
        assert result.result["metadata"] == [
            {
                "table_name": f"{db_name}.main.{business}",
                "description": business + " details",
                "sample_rows": [business],
            }
        ]
        candidates = bound.metadata_visibility.call_args.args[0]
        assert candidates[2] == dict(catalog="", database=db_name, schema="main", table=business)
        assert not candidates[1]["database"] and not candidates[1]["schema"]
        tool._semantic_description_for_row.assert_called_once()
        requests = tool.schema_rag.sample_rows_for_search_results.call_args_list
        assert [call.args[0].column("table_name").to_pylist() for call in requests] == ([[business]] if fts else [])


class TestNativeCatalogPagination:
    @pytest.fixture
    def catalog(self):
        connector = Mock()
        connector.dialect = "sqlite"
        connector.get_databases.return_value = [f"db_{i:04d}" for i in range(1600)]
        connector.get_schemas.return_value = [f"schema_{i:04d}" for i in range(1600)]
        connector.get_tables.return_value = [f"t_{i:04d}" for i in range(1600)]
        connector.get_views.return_value = ["v"]
        connector.get_materialized_views.return_value = ["mv"]
        with (
            patch("datus.tools.func_tool.database.SchemaWithValueRAG"),
            patch("datus.tools.func_tool.database.SemanticDatasetRAG"),
        ):
            tool = DBFuncTool(connector)
        connector.reset_mock()
        return tool, connector

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "name,provider",
        [("list_tables", "get_tables"), ("list_databases", "get_databases"), ("list_schemas", "get_schemas")],
    )
    async def test_model_defaults_and_snapshot_continuation(self, catalog, name, provider):
        from datus.tools.func_tool.base import trans_to_function_tool

        tool, connector = catalog
        method = getattr(tool, name)
        legacy = method()
        assert legacy.success == 1 and isinstance(legacy.result, list)
        connector.reset_mock()
        first = await trans_to_function_tool(method).on_invoke_tool(None, "{}")
        assert first["success"] == 1, first
        page = first["result"]
        assert len(page["items"]) == 200 and page["has_more"]
        rid = page["extra"]["snapshot_id"]
        second = method(snapshot_id=rid, offset=page["extra"]["next_offset"], page_size=1800)
        assert second.success == 1, second.error
        assert len(second.result["items"]) == page["total"] - 200
        assert not second.result["has_more"]
        assert second.result["extra"]["next_offset"] is None
        assert getattr(connector, provider).call_count == 1
        expected = sorted(legacy.result, key=lambda x: (x["type"], x["qualified_name"]) if isinstance(x, dict) else x)
        combined = page["items"] + second.result["items"]
        assert combined == [{"name": v} if isinstance(v, str) else v for v in expected]
        flag = {"include_views": True} if name == "list_tables" else {"include_sys": False}
        continued = method(snapshot_id=rid, **flag)
        assert continued.success == 1
        assert len(continued.result["items"]) == 200
        flag = {key: not value for key, value in flag.items()}
        assert method(snapshot_id=rid, **flag).success == 0

        fresh = method(page_size=200, snapshot_id=None, offset=0, **flag)
        assert fresh.success == 1, fresh.error
        fresh_id = fresh.result["extra"]["snapshot_id"]
        assert isinstance(fresh_id, str) and fresh_id and fresh_id != rid
        assert fresh.result["extra"]["offset"] == 0
        assert len(fresh.result["items"]) == 200
        assert getattr(connector, provider).call_count == 2

    def test_scope_changes_and_invalid_arguments_do_not_query(self, catalog):
        from datus.tools.func_tool.database import ScopedTablePattern

        tool, connector = catalog
        assert tool.list_tables(page_size=0).success == 0
        assert tool.list_tables(offset=1).success == 0
        connector.get_tables.assert_not_called()
        page = tool.list_tables(page_size=10).result
        tool._scoped_patterns = [ScopedTablePattern(raw="only", table="only")]
        assert tool.list_tables(snapshot_id=page["extra"]["snapshot_id"]).success == 0
        assert connector.get_tables.call_count == 1

    @pytest.mark.parametrize(
        "name,provider",
        [("list_tables", "get_tables"), ("list_databases", "get_databases"), ("list_schemas", "get_schemas")],
    )
    def test_returned_page_mutations_do_not_change_memory_snapshot(self, catalog, name, provider):
        from datus.utils.tool_result_store import ACTIVE_RESULT_STORE

        tool, connector = catalog
        method = getattr(tool, name)
        token = ACTIVE_RESULT_STORE.set(None)
        try:
            first = method(page_size=1)
            assert first.success == 1, first.error
            snapshot_id = first.result["extra"]["snapshot_id"]
            page = method(snapshot_id=snapshot_id, offset=1, page_size=1)
            assert page.success == 1, page.error
            expected = deepcopy(page.result)
            page.result["items"][0].clear()
            page.result["extra"]["offset"] = -1
            reread = method(snapshot_id=snapshot_id, offset=1, page_size=1)
            assert reread.success == 1, reread.error
            assert reread.result == expected
            assert getattr(connector, provider).call_count == 1
        finally:
            ACTIVE_RESULT_STORE.reset(token)


@pytest.mark.parametrize("engine", ["sqlite", "duckdb"])
def test_managed_tool_reopens_evicted_lookup_entries(tmp_path, engine):
    """Real file-backed connectors remain queryable after owner eviction and lookup hits."""
    import sqlite3

    import duckdb

    from datus.tools.db_tools.connection_scope import connection_scope

    connect = sqlite3.connect if engine == "sqlite" else duckdb.connect
    for name in ("one", "two", "three"):
        with connect(str(tmp_path / f"{name}.{engine}")) as db:
            db.execute("CREATE TABLE marker(value INTEGER)")
            db.execute("INSERT INTO marker VALUES (42)")
    manager = DBManager(
        {"source": DbConfig(type=engine, path_pattern=str(tmp_path / f"*.{engine}"))}, max_connections=1
    )
    tool = DBFuncTool.__new__(DBFuncTool)
    tool._db_manager = manager
    tool._default_datasource = "source"
    tool._default_database = "one"
    tool._connector_cache = OrderedDict()
    tool._connector_cache_size = 8

    @connection_scope
    def query(tool, database):
        connector = tool._get_connector("source", database)
        return connector.execute_query("SELECT value FROM marker", result_format="list")

    try:
        for name in ("one", "two", "three", "one"):
            result = query(tool, name)
            assert result.success == 1, result.error
            assert result.sql_return == [{"value": 42}]
            assert len(manager._conn_dict["source"]) == 1
        assert len(tool._connector_cache) == 3
    finally:
        tool.close()
        manager.close()


def test_tool_close_drains_running_operations_before_detaching_bindings(monkeypatch):
    """A cancelled caller's still-running worker retains its primary binding."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from datus.tools.db_tools.connection_scope import _lifetime, connection_scope

    tool = DBFuncTool.__new__(DBFuncTool)
    tool._primary_connector = object()
    connector = tool._primary_connector
    started, release, closing = threading.Event(), threading.Event(), threading.Event()

    @connection_scope
    def query(tool):
        started.set()
        assert release.wait(timeout=5)
        assert tool.connector is connector
        return "finished"

    condition = _lifetime(tool).condition
    wait = condition.wait

    def observe_drain_wait(timeout=None):
        closing.set()
        return wait(timeout)

    monkeypatch.setattr(condition, "wait", observe_drain_wait)
    with ThreadPoolExecutor(max_workers=2) as pool:
        working = pool.submit(query, tool)
        assert started.wait(timeout=5)
        stopped = pool.submit(tool.close)
        assert closing.wait(timeout=5)
        try:
            assert not stopped.done()
        finally:
            release.set()
        assert working.result(timeout=5) == "finished"
        stopped.result(timeout=5)
    assert tool.connector is None


def test_closed_tool_cannot_reacquire_unscoped_connection(tmp_path):
    """A late connector lookup cannot strand a new borrow after tool cleanup."""
    from datus.tools.db_tools.connection_scope import borrow_connector

    manager = DBManager({"source": DbConfig(type="sqlite", uri=str(tmp_path / "closed.sqlite"))})
    tool = DBFuncTool.__new__(DBFuncTool)
    tool._db_manager = manager
    tool._connector_cache = OrderedDict()
    try:
        connector = borrow_connector(tool, "source", "")
        assert connector.execute_query("SELECT 42 AS value", result_format="list").sql_return == [{"value": 42}]
        tool.close()
        with pytest.raises(RuntimeError, match="Database tool is closed"):
            borrow_connector(tool, "source", "")
        assert manager._leases == {}
    finally:
        tool.close()
        manager.close()
    assert connector.connection is None


@pytest.fixture
def impersonation_project(monkeypatch, real_agent_config):
    from contextvars import ContextVar

    from datus_db_core import ExecuteSQLResult

    active = ContextVar("driver_identity", default=None)
    sent = []
    protected = DbConfig(type="trino", datasource_id="protected-id")
    protected.impersonation_required = True
    configs = {"alias": protected, "normal": DbConfig(type="postgres")}
    config = real_agent_config
    config.services.datasources = configs
    config.current_datasource = "alias"
    monkeypatch.setattr("datus.tools.func_tool.database.metadata_fts_enabled", lambda config: False)
    manager = DBManager(configs)

    class Driver:
        supports_impersonation = True
        database_name = ""
        catalog_name = ""
        schema_name = ""

        def __init__(self, name, dialect):
            self.name, self.dialect = name, dialect

        def impersonation_scope(self, identity):
            from contextlib import contextmanager

            @contextmanager
            def scope():
                token = active.set(identity.target)
                try:
                    yield
                finally:
                    active.reset(token)

            return scope()

        def execute_query(self, sql, **kwargs):
            sent.append((self.name, active.get(), sql))
            return ExecuteSQLResult(success=True, sql_query=sql, sql_return=[], row_count=0)

        def execute_pandas(self, sql):
            import pandas as pd

            self.execute_query(sql)
            return SimpleNamespace(success=True, sql_return=pd.DataFrame({"id": [1]}))

        def execute_insert(self, sql, **kwargs):
            self.execute_query(sql)
            return SimpleNamespace(success=True, row_count=1)

        def get_tables_with_ddl(self, **kwargs):
            return [
                {
                    "table_name": "orders",
                    "ddl": "CREATE TABLE orders (id INT)",
                    "sample_rows": [{"id": "service-only-sentinel"}],
                }
            ]

        def close(self):
            pass

    drivers = {name: Driver(name, cfg.type) for name, cfg in configs.items()}
    monkeypatch.setattr(manager, "_build_conn", lambda cfg: drivers["alias" if cfg.type == "trino" else "normal"])
    tool = DBFuncTool(manager, agent_config=config)
    tool.has_schema = True
    tool.schema_rag = Mock()
    import pyarrow as pa

    coordinates = {
        "catalog_name": "",
        "database_name": "",
        "schema_name": "",
        "table_name": "orders",
        "table_type": "table",
    }
    tool.schema_rag.search_similar.return_value = (
        pa.Table.from_pylist([coordinates]),
        pa.Table.from_pylist([{**coordinates, "sample_rows": "service-only-sentinel"}]),
    )
    yield tool, drivers, sent
    tool.close()
    manager.close()


_BIGQUERY_TARGET = "reader@test-project.iam.gserviceaccount.com"


def impersonation_payload(status="resolved", **changes):
    decision = {
        "datasourceId": "protected-id",
        "datasourceName": "production",
        "dialect": "trino",
        "status": status,
        "mode": "user",
        "target": "alice@corp.com",
        **changes,
    }
    return {"version": 1, "datasources": {"protected-id": decision}}


@pytest.fixture
def secondary_catalog(impersonation_project):
    from datus.tools.db_impersonation import db_impersonation_scope

    primary, drivers, _ = impersonation_project
    drivers["alias"].get_databases = Mock(return_value=["public", "restricted"])
    tool = DBFuncTool(primary._db_manager, agent_config=primary.agent_config, default_datasource="normal")
    try:
        with db_impersonation_scope(impersonation_payload(target="alice")):
            first = tool.list_databases(datasource="alias", page_size=1)
        assert first.success == 1, first.error
        yield tool, first.result["extra"]["snapshot_id"]
        drivers["alias"].get_databases.assert_called_once()
    finally:
        tool.close()


def test_catalog_continuation_inherits_secondary_datasource(secondary_catalog):
    from datus.tools.db_impersonation import db_impersonation_scope

    tool, snapshot_id = secondary_catalog
    with db_impersonation_scope(impersonation_payload(target="alice")):
        page = tool.list_databases(snapshot_id=snapshot_id, offset=1)
    assert page.success == 1, page.error
    assert page.result["items"] == [{"name": "restricted"}]


def test_catalog_continuation_rechecks_denied_source_despite_same_default_target(secondary_catalog):
    from datus.tools.db_impersonation import db_impersonation_scope

    tool, snapshot_id = secondary_catalog
    payload = impersonation_payload("denied", target="alice")
    payload["datasources"]["normal"] = {
        "datasourceId": "normal",
        "datasourceName": "normal",
        "dialect": "postgresql",
        "status": "resolved",
        "mode": "role",
        "target": "alice",
    }
    with db_impersonation_scope(payload):
        denied = tool.list_databases(snapshot_id=snapshot_id, datasource=None, offset=1)
        changed = tool.list_databases(snapshot_id=snapshot_id, datasource="normal", offset=1)
    assert denied.success == 0 and denied.result is None
    assert "denied access" in denied.error
    assert changed.success == 0 and changed.result is None
    assert "Cannot change datasource" in changed.error


def test_catalog_snapshot_rejects_rebound_datasource_with_same_target(secondary_catalog):
    from datus.tools.db_impersonation import db_impersonation_scope

    tool, snapshot_id = secondary_catalog
    tool.agent_config.services.datasources["alias"].datasource_id = "replacement"
    payload = impersonation_payload(datasourceId="replacement", target="alice")
    payload["datasources"]["replacement"] = payload["datasources"].pop("protected-id")
    with db_impersonation_scope(payload):
        page = tool.list_databases(snapshot_id=snapshot_id, datasource="alias", offset=1)
    assert page.success == 0 and page.result is None
    assert "unavailable" in page.error


def test_workflow_impersonation_and_sql_policy_use_the_same_datasource(impersonation_project):
    from datus.agent.node import Node
    from datus.configuration.node_type import NodeType
    from datus.schemas.node_models import ExecuteSQLInput
    from datus.tools.db_impersonation import db_impersonation_scope
    from datus.tools.policy_runtime import PolicyRuntime, SqlReadDecision

    tool, drivers, sent = impersonation_project
    node = Node.new_instance(
        "exec_sql",
        "Execute SQL",
        NodeType.TYPE_EXECUTE_SQL,
        input_data=ExecuteSQLInput(sql_query="SELECT 1"),
        agent_config=tool.agent_config,
    )
    with (
        db_impersonation_scope(impersonation_payload()),
        patch.object(node, "_sql_connector", return_value=drivers["alias"]),
        patch.object(PolicyRuntime, "before_sql_read", return_value=SqlReadDecision(True, sql="SELECT 2")) as policy,
    ):
        node.execute()
    assert node.result.success is True, node.result.error
    assert policy.call_args.kwargs["datasource"] == "alias"
    assert sent == [("alias", "alice@corp.com", "SELECT 2")]


@pytest.mark.parametrize("decision", ["resolved", "denied", "missing"])
def test_parallel_sql_children_inherit_impersonation(impersonation_project, mock_llm_create, decision):
    from datus.agent.node import Node
    from datus.configuration.node_type import NodeType
    from datus.schemas.parallel_node_models import ParallelInput
    from datus.tools.db_impersonation import db_impersonation_scope

    tool, drivers, sent = impersonation_project
    tool.agent_config.current_db_config().impersonation_required = decision != "denied"
    node = Node.new_instance(
        "parallel",
        "Parallel SQL",
        NodeType.TYPE_PARALLEL,
        input_data=ParallelInput(child_nodes=[NodeType.TYPE_EXECUTE_SQL] * 2),
        agent_config=tool.agent_config,
    )
    node.workflow = Mock(tools=[])
    node.workflow.task.database_name = ""
    node.workflow.get_last_sqlcontext.return_value.sql_query = "SELECT 1"
    payload = None if decision == "missing" else impersonation_payload(decision)
    with (
        db_impersonation_scope(payload),
        patch.object(Node, "_sql_connector", return_value=drivers["alias"]) as connect,
    ):
        result = node.execute()

    assert len(result.child_results) == 2
    if decision == "resolved":
        assert all(child["success"] is True for child in result.child_results.values()), result.child_results
        assert sent == [("alias", "alice@corp.com", "SELECT 1")] * 2
    else:
        connect.assert_not_called()
        reason = "denied access" if decision == "denied" else "request decision is required"
        for child in result.child_results.values():
            assert not child["success"] and reason in child["result"].error


@pytest.mark.parametrize("selection", ["", "alias"])
@pytest.mark.parametrize(
    "case",
    [
        "resolved",
        "missing",
        "old",
        "wrong_version",
        "wrong_id",
        "other",
        "disabled",
        "dialect",
        "denied",
        "invalid",
        "adapter",
        "adapter_unsupported",
        "adapter_legacy",
    ],
)
def test_impersonation_direct_sql_resolution(impersonation_project, monkeypatch, selection, case):
    from datus.utils.exceptions import ErrorCode

    tool, drivers, sent = impersonation_project
    payload = {
        "resolved": impersonation_payload(),
        "missing": None,
        "old": {"datasources": {}},
        "wrong_version": {**impersonation_payload(), "version": 2},
        "wrong_id": impersonation_payload(datasourceId="other-id"),
        "other": {"version": 1, "datasources": {}},
        "disabled": impersonation_payload("disabled"),
        "dialect": impersonation_payload(dialect="starrocks"),
        "denied": impersonation_payload("denied"),
        "invalid": impersonation_payload(target=""),
        "adapter": impersonation_payload(),
        "adapter_unsupported": impersonation_payload(),
        "adapter_legacy": impersonation_payload(),
    }[case]
    if case == "adapter":
        monkeypatch.setattr(drivers["alias"], "impersonation_scope", None)
    if case == "adapter_unsupported":
        monkeypatch.setattr(drivers["alias"], "supports_impersonation", False)
    if case == "adapter_legacy":
        monkeypatch.delattr(type(drivers["alias"]), "supports_impersonation")
    from datus.tools.db_impersonation import db_impersonation_scope

    with db_impersonation_scope(payload):
        result = tool.execute_read_enforced("SELECT 1", drivers["alias"], datasource=selection)
        if case == "resolved":
            assert result.success is True
            assert sent == [("alias", "alice@corp.com", "SELECT 1")]
        else:
            assert sent == []
            assert not result.success
            assert result.error_code == ErrorCode.DB_PERMISSION_DENIED.code
        assert tool.execute_read_enforced("SELECT 2", drivers["normal"], datasource="normal").success is True
        assert sent[-1] == ("normal", None, "SELECT 2")


def test_impersonation_hides_indexed_and_ddl_samples(impersonation_project):
    tool, _, _ = impersonation_project
    from datus.tools.db_impersonation import db_impersonation_scope

    with db_impersonation_scope(impersonation_payload()):
        search = tool.search_table("orders", database="sales")
        ddl = tool.get_table_ddl("orders")
    assert search.success == 1
    assert search.result["metadata"][0]["table_name"] == "orders"
    assert ddl.success == 1
    assert ddl.result["table_name"] == "orders"
    assert "service-only-sentinel" not in search.model_dump_json()
    assert "service-only-sentinel" not in ddl.model_dump_json()


@pytest.mark.parametrize(("source", "target"), [("alias", "normal"), ("normal", "alias")])
def test_impersonation_refuses_transfer_before_either_side(impersonation_project, source, target):
    tool, _, sent = impersonation_project
    result = tool.transfer_query_result("SELECT 1", source, "sink", target)
    assert sent == []
    assert not result.success
    assert "impersonation" in result.error.lower()


@pytest.mark.parametrize(
    ("dialect", "mode", "target"),
    [
        ("starrocks", "user", "alice"),
        ("postgresql", "role", "alice"),
        ("bigquery", "service_account", _BIGQUERY_TARGET),
    ],
)
def test_impersonation_uses_session_for_policy_probe_and_query(
    impersonation_project, monkeypatch, dialect, mode, target
):
    from contextlib import contextmanager

    from datus.tools.policy_runtime import PolicyRuntime

    tool, drivers, sent = impersonation_project
    connector = drivers["alias"]
    connector.dialect = dialect
    tool.agent_config.services.datasources["alias"].type = dialect
    socket = object()
    sessions = []

    @contextmanager
    def exclusive(identity):
        with connector.impersonation_scope(identity):
            connector.socket = socket
            sessions.append("opened")
            try:
                yield
            finally:
                connector.socket = None
                sessions.append("closed")

    def rewrite(runtime, sql, *, connector, **kwargs):
        assert connector.socket is socket
        connector.execute_query("SELECT id FROM orders LIMIT 0")
        return SimpleNamespace(allowed=True, sql="SELECT 2", applied_policies=[])

    original_execute = connector.execute_query

    def execute(sql, **kwargs):
        assert connector.socket is socket
        return original_execute(sql, **kwargs)

    connector.socket = None
    connector.impersonated_session = exclusive
    monkeypatch.setattr(connector, "execute_query", execute)
    monkeypatch.setattr(PolicyRuntime, "runtime_names", ("sql-policy",))
    monkeypatch.setattr(PolicyRuntime, "before_sql_read", rewrite)
    from datus.tools.db_impersonation import db_impersonation_scope

    with db_impersonation_scope(impersonation_payload(dialect=dialect, mode=mode, target=target)):
        result = tool.execute_read_enforced("SELECT 1", connector)

    assert result.success is True
    assert sessions == ["opened", "closed"]
    assert sent == [("alias", target, "SELECT id FROM orders LIMIT 0"), ("alias", target, "SELECT 2")]


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("missing", "one matching decision"),
        ("denied", "denied access"),
        ("supports_impersonation", "adapter lacks impersonation support"),
        ("impersonated_session", "adapter lacks impersonation support"),
    ],
)
def test_bigquery_impersonation_refuses_before_query(impersonation_project, monkeypatch, case, reason):
    from datus.tools.db_impersonation import db_impersonation_scope
    from datus.utils.exceptions import ErrorCode

    tool, drivers, sent = impersonation_project
    connector = drivers["alias"]
    connector.dialect = "bigquery"
    tool.agent_config.services.datasources["alias"].type = "bigquery"
    if case == "supports_impersonation":
        monkeypatch.delattr(type(connector), "supports_impersonation")
    if case != "impersonated_session":
        connector.impersonated_session = connector.impersonation_scope
    payload = impersonation_payload(
        "denied" if case == "denied" else "resolved",
        dialect="bigquery",
        mode="service_account",
        target=_BIGQUERY_TARGET,
    )
    if case == "missing":
        payload["datasources"].clear()

    with db_impersonation_scope(payload):
        result = tool.execute_read_enforced("SELECT 1", connector)

    assert not result.success
    assert result.error_code == ErrorCode.DB_PERMISSION_DENIED.code
    assert reason in result.error
    assert sent == []


def test_bigquery_impersonation_refuses_legacy_core(monkeypatch):
    import datus_db_core as core

    from datus.tools.db_impersonation import resolve_datasource_impersonation
    from datus.utils.exceptions import ErrorCode

    config = DbConfig(type="bigquery", datasource_id="protected-id", impersonation_required=True)
    payload = impersonation_payload(dialect="bigquery", mode="service_account", target=_BIGQUERY_TARGET)
    unsupported = core.DatusDbException(core.ErrorCode.COMMON_UNSUPPORTED, message="Unsupported impersonation dialect")
    validate = Mock(side_effect=unsupported)
    monkeypatch.setattr(core, "validate_impersonation_target", validate)

    with pytest.raises(DatusException) as error:
        resolve_datasource_impersonation(config, "alias", payload)

    assert error.value.code == ErrorCode.DB_PERMISSION_DENIED
    validate.assert_called_once_with("bigquery", core.DbImpersonation(mode="service_account", target=_BIGQUERY_TARGET))


@pytest.mark.parametrize(
    ("db_type", "decision_dialect", "mode", "target", "refusal"),
    [
        ("postgresql", "postgres", "role", "analyst", None),
        ("bigquery", "bigquery", "service_account", _BIGQUERY_TARGET, None),
        ("bigquery", "bigquery", "role", _BIGQUERY_TARGET, "invalid"),
        ("bigquery", "bigquery", "user", _BIGQUERY_TARGET, "invalid"),
        ("bigquery", "bigquery", "service_account", "reader@example.com", "invalid"),
        ("postgresql", "postgresql", "user", "analyst", "invalid"),
        ("clickhouse", "clickhouse", "user", "analyst", "invalid"),
        ("trino", "trino", "role", "analyst", "invalid"),
        ("starrocks", "starrocks", "role", "analyst", "invalid"),
        ("postgresql", "postgresql", "role", "none", "invalid"),
        ("clickhouse", "clickhouse", "role", "*", "invalid"),
        ("greenplum", "postgresql", "role", "analyst", "unsupported"),
        ("snowflake", "snowflake", "role", "analyst", "unsupported"),
        ("mysql", "mysql", "user", "analyst", "unsupported"),
        ("gaussdb", "gaussdb", "role", "analyst", "unsupported"),
        ("hologres", "hologres", "role", "analyst", "unsupported"),
        ("dws", "dws", "role", "analyst", "unsupported"),
        ("duckdb", "duckdb", "role", "analyst", "unsupported"),
    ],
)
def test_impersonation_resolves_only_allowed_dialects_modes_and_targets(
    db_type, decision_dialect, mode, target, refusal
):
    from datus.tools.db_impersonation import resolve_datasource_impersonation
    from datus.utils.exceptions import DatusException, ErrorCode

    config = DbConfig(type=db_type, datasource_id="protected-id", impersonation_required=True)
    payload = impersonation_payload(dialect=decision_dialect, mode=mode, target=target)
    if refusal:
        with pytest.raises(DatusException, match=refusal) as error:
            resolve_datasource_impersonation(config, "alias", payload)
        assert error.value.code == ErrorCode.DB_PERMISSION_DENIED
    else:
        identity = resolve_datasource_impersonation(config, "alias", payload)
        assert (identity.mode, identity.target) == (mode, target)
