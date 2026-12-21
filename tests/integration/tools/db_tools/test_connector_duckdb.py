"""Integration tests for DuckdbConnector against a pre-built sample DuckDB file.

These tests exercise `get_tables_with_ddl`, `get_schemas`, and query execution
against the shipped `datus/sample_data/duckdb-demo.duckdb` fixture. The in-memory
round-trip tests (insert/update/delete) below do NOT need the sample file and
run hermetically.

`datus/sample_data/duckdb-demo.duckdb` is produced by `build_scripts/build_test_data.sh`;
tests that depend on it auto-skip when the file is absent.
"""

import uuid
from pathlib import Path

import pytest

from datus.tools.db_tools.config import DuckDBConfig
from datus.tools.db_tools.duckdb_connector import DuckdbConnector
from datus.utils.exceptions import DatusException, ErrorCode

# Resolve the sample duckdb path against the repo root rather than CWD, so
# the fixture skip reflects genuine absence of the file (IDE runners and the
# unit-test harness chdir tests into per-test tmp dirs, which breaks CWD-
# relative paths).
_SAMPLE_DB = Path(__file__).resolve().parents[4] / "datus" / "sample_data" / "duckdb-demo.duckdb"


@pytest.fixture
def duckdb_connector() -> DuckdbConnector:
    """DuckdbConnector bound to the pre-built sample DB.

    Skips (does not fail) when the sample file is absent — tests that rely on
    it are genuinely integration tests requiring `build_scripts/build_test_data.sh`.
    """
    if not _SAMPLE_DB.is_file():
        pytest.skip(f"{_SAMPLE_DB} not built; run build_scripts/build_test_data.sh to generate it")
    config = DuckDBConfig(db_path=str(_SAMPLE_DB))
    return DuckdbConnector(config)


@pytest.fixture
def duckdb_memory_connector() -> DuckdbConnector:
    config = DuckDBConfig(db_path="duckdb:///:memory:", database_name="quickstart")
    return DuckdbConnector(config)


def test_get_table_with_ddl(duckdb_connector: DuckdbConnector):
    tables = duckdb_connector.get_tables_with_ddl()
    assert len(tables) > 0
    for t in tables:
        values = duckdb_connector.get_sample_rows(
            tables=[t["table_name"]],
            top_n=5,
            database_name=t["database_name"],
            schema_name=t["schema_name"],
        )
        assert len(values) > 0
        assert values[0]["table_name"] == t["table_name"]
        assert values[0]["database_name"] == t["database_name"]
        assert values[0]["schema_name"] == t["schema_name"]


def test_get_views_with_ddl(duckdb_connector: DuckdbConnector):
    views = duckdb_connector.get_views_with_ddl()
    assert isinstance(views, list)
    # Sample DuckDB may have 0 views; verify the API contract (list, each item
    # is a dict with the standard keys). `"table_name" in v` also passes for
    # strings / tuples, so assert isinstance(v, dict) first.
    for v in views:
        assert isinstance(v, dict), f"view entry must be dict, got {type(v).__name__}: {v!r}"
        assert {"table_name", "database_name", "schema_name"}.issubset(v)


def test_get_table_schema(duckdb_connector: DuckdbConnector):
    schema = duckdb_connector.get_schema(table_name="search_trends")
    assert len(schema) > 0

    assert len(duckdb_connector.get_schema()) == 0

    with pytest.raises(DatusException, match=ErrorCode.DB_QUERY_METADATA_FAILED.code):
        duckdb_connector.get_schema(table_name="unexist_table")


def test_execute_query(duckdb_connector: DuckdbConnector):
    duckdb_connector.test_connection()

    res = duckdb_connector.execute_query("select * from bank_failures limit 10", result_format="list")
    assert res.success
    assert len(res.sql_return) > 0
    assert isinstance(res.sql_return[0], dict)

    res = duckdb_connector.execute_query("select * from unexist_table")
    assert not res.success
    assert ErrorCode.DB_TABLE_NOT_EXISTS.code in res.error


def test_get_schemas(duckdb_connector: DuckdbConnector):
    schemas = duckdb_connector.get_schemas()
    assert len(schemas) > 0
    schemas = duckdb_connector.get_schemas(database_name="nonexists")
    assert len(schemas) == 0


@pytest.mark.acceptance
def test_insert_round_trip(duckdb_memory_connector: DuckdbConnector):
    suffix = uuid.uuid4().hex[:8]
    table_name = f"datus_insert_test_{suffix}"

    duckdb_memory_connector.switch_context(database_name="quickstart")

    create_sql = f"""
    CREATE TABLE IF NOT EXISTS {table_name} (
        id BIGINT PRIMARY KEY,
        name VARCHAR(64)
    );
    """
    drop_sql = f"DROP TABLE IF EXISTS {table_name}"

    create_result = duckdb_memory_connector.execute_ddl(create_sql)
    assert create_result.success, create_result.error

    try:
        # Insert two rows
        insert_res = duckdb_memory_connector.execute_insert(
            f"INSERT INTO {table_name} (id, name) VALUES (1, 'Alice'), (2, 'Bob')"
        )
        assert insert_res.success

        # Verify rows
        final_query = duckdb_memory_connector.execute(
            {
                "sql_query": f"SELECT id, name FROM {table_name} ORDER BY id",
            },
            result_format="list",
        )
        assert final_query.success is True
        rows = final_query.sql_return
        assert [{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}] == rows
    finally:
        duckdb_memory_connector.execute_ddl(drop_sql)


@pytest.mark.acceptance
def test_update_round_trip(duckdb_memory_connector: DuckdbConnector):
    suffix = uuid.uuid4().hex[:8]
    table_name = f"datus_update_test_{suffix}"

    duckdb_memory_connector.switch_context(database_name="quickstart")

    create_sql = f"""
    CREATE TABLE IF NOT EXISTS {table_name} (
        id BIGINT PRIMARY KEY,
        name VARCHAR(64)
    );
    """
    drop_sql = f"DROP TABLE IF EXISTS {table_name}"

    create_result = duckdb_memory_connector.execute_ddl(create_sql)
    assert create_result.success, create_result.error

    try:
        duckdb_memory_connector.execute_insert(f"INSERT INTO {table_name} (id, name) VALUES (1, 'Alice'), (2, 'Bob')")

        # Perform UPDATE
        update_res = duckdb_memory_connector.execute(
            {"sql_query": f"UPDATE {table_name} SET name = 'Alice Updated' WHERE id = 1"},
            result_format="list",
        )
        assert update_res.success is True

        # Verify
        final_query = duckdb_memory_connector.execute(
            {"sql_query": f"SELECT id, name FROM {table_name} ORDER BY id"},
            result_format="list",
        )
        rows = final_query.sql_return
        assert rows[0]["id"] == 1 and rows[0]["name"] == "Alice Updated"
        assert rows[1]["id"] == 2 and rows[1]["name"] == "Bob"
    finally:
        duckdb_memory_connector.execute_ddl(drop_sql)


@pytest.mark.acceptance
def test_delete_round_trip(duckdb_memory_connector: DuckdbConnector):
    suffix = uuid.uuid4().hex[:8]
    table_name = f"datus_delete_test_{suffix}"

    duckdb_memory_connector.switch_context(database_name="quickstart")

    create_sql = f"""
    CREATE TABLE IF NOT EXISTS {table_name} (
        id BIGINT PRIMARY KEY,
        name VARCHAR(64)
    );
    """
    drop_sql = f"DROP TABLE IF EXISTS {table_name}"

    create_result = duckdb_memory_connector.execute_ddl(create_sql)
    assert create_result.success, create_result.error

    try:
        duckdb_memory_connector.execute_insert(f"INSERT INTO {table_name} (id, name) VALUES (1, 'Alice'), (2, 'Bob')")

        # Perform DELETE
        delete_res = duckdb_memory_connector.execute(
            {"sql_query": f"DELETE FROM {table_name} WHERE id = 2"},
            result_format="list",
        )
        assert delete_res.success is True

        # Verify only id=1 remains
        final_query = duckdb_memory_connector.execute(
            {"sql_query": f"SELECT id, name FROM {table_name} ORDER BY id"},
            result_format="list",
        )
        rows = final_query.sql_return
        assert rows == [{"id": 1, "name": "Alice"}]
    finally:
        duckdb_memory_connector.execute_ddl(drop_sql)


@pytest.mark.component
@pytest.mark.timeout(20)
def test_cached_manager_releases_shared_file_after_each_query(tmp_path):
    import subprocess
    import sys

    from datus.configuration.agent_config import DbConfig
    from datus.tools.db_tools.db_manager import DBManager

    path = str(tmp_path / "shared.duckdb")
    source = DbConfig(type="duckdb", uri=path, extra={"close_after_use": True})
    with DBManager({"shared": source}) as manager:
        writer = manager.first_conn("shared")
        assert writer.execute_ddl("CREATE TABLE orders AS SELECT 42 AS n").success is True
        assert writer.execute_query("SELECT n FROM orders", "list").sql_return == [{"n": 42}]
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import duckdb,sys; duckdb.connect(sys.argv[1]).execute('UPDATE orders SET n=43').close()",
                path,
            ],
            check=True,
            timeout=10,
        )
        assert manager.first_conn("shared").execute_query("SELECT n FROM orders", "list").sql_return == [{"n": 43}]


@pytest.mark.component
@pytest.mark.timeout(30)
def test_cached_manager_can_read_while_another_process_holds_a_reader(tmp_path):
    import subprocess
    import sys

    import duckdb

    from datus.configuration.agent_config import DbConfig
    from datus.tools.db_tools.db_manager import DBManager

    path = str(tmp_path / "shared.duckdb")
    with duckdb.connect(path) as db:
        db.execute("CREATE TABLE orders AS SELECT 42 AS n")

    source = DbConfig(type="duckdb", uri=path, extra={"close_after_use": True, "read_only_queries": True})
    hold_reader = """
import duckdb, sys
with duckdb.connect(sys.argv[1], read_only=True) as db:
    print(db.execute("SELECT n FROM orders").fetchone()[0], flush=True)
    sys.stdin.read()
"""
    with DBManager({"shared": source}) as manager:
        with subprocess.Popen(
            [sys.executable, "-c", hold_reader, path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as reader:
            try:
                assert reader.stdout.readline().strip() == "42"
                # Include the manager's eager connection probe in the overlap.
                connector = manager.first_conn("shared")
                assert connector.test_connection() is True
                assert "shared" in connector.get_databases()
                assert "main" in connector.get_schemas(database_name="shared")
                assert connector.get_tables() == ["shared.main.orders"]
                assert connector.get_schema(table_name="orders")[0]["name"] == "n"
                assert connector.get_sample_rows(tables=["orders"])[0]["sample_rows"].splitlines() == ["n", "42"]
                assert connector.execute_query("SELECT n FROM orders LIMIT 1", "list").sql_return == [{"n": 42}]
                assert connector.connection is None
                assert reader.poll() is None
            finally:
                reader.communicate(timeout=10)
        assert reader.returncode == 0
        assert manager.first_conn("shared") is connector
        assert connector.execute_update("UPDATE orders SET n=43").success is True
        assert connector.execute_query("SELECT n FROM orders", "list").sql_return == [{"n": 43}]
