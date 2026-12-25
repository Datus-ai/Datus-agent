"""Unit tests for DuckdbConnector.connect() — guards the in-process config
alignment that lets datus and SQLAlchemy+duckdb_engine clients coexist."""

import sqlite3
import sys
import threading
import time
import types
from contextlib import closing
from unittest.mock import Mock

import duckdb
import pytest
import sqlalchemy
from sqlalchemy.pool import StaticPool

from datus.tools.db_tools.config import DuckDBConfig
from datus.tools.db_tools.duckdb_connector import DuckdbConnector
from datus.utils.exceptions import DatusException, ErrorCode


def _fake_duckdb_engine(monkeypatch):
    module = types.ModuleType("duckdb_engine")
    module.__version__ = "test"
    monkeypatch.setitem(sys.modules, "duckdb_engine", module)


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "smoke.duckdb")


def test_connect_and_close(db_path):
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path))
    connector.connect()
    assert isinstance(connector.connection, duckdb.DuckDBPyConnection)
    connector.connection.execute("SELECT 1").fetchone()

    connector.close()
    assert connector.connection is None


@pytest.mark.parametrize(
    "statement",
    [
        "SELECT * FROM read_text('{csv}')",
        "SELECT * FROM read_csv_auto('{csv}')",
        "SELECT * FROM sqlite_scan('{sqlite}', 'items')",
        "ATTACH '{sqlite}' AS external_db",
    ],
    ids=["read_text", "read_csv_auto", "sqlite_scan", "attach"],
)
def test_default_duckdb_rejects_external_access(tmp_path, statement):
    csv = tmp_path / "items.csv"
    csv.write_text("id\n42\n")
    sqlite = tmp_path / "items.sqlite"
    with closing(sqlite3.connect(sqlite)) as db:
        db.execute("CREATE TABLE items AS SELECT 42 AS id")
    sql = statement.format(csv=csv.as_posix().replace("'", "''"), sqlite=sqlite.as_posix().replace("'", "''"))

    connector = DuckdbConnector(DuckDBConfig(db_path=":memory:"))
    try:
        with connector.exclusive_connection() as connection:
            # Keep the sqlite_scan probe offline even if the default regresses.
            connection.execute("SET autoinstall_known_extensions=false")
            connection.execute("CREATE TABLE local_items AS SELECT 7 AS id")
            with pytest.raises(duckdb.Error, match=r"(file system operations|Loading external extensions) .*disabled"):
                connection.execute(sql)
            assert connection.execute("SELECT * FROM local_items").fetchall() == [(7,)]
    finally:
        connector.close()


def test_empty_iceberg_config_keeps_external_access_disabled():
    with closing(DuckdbConnector(DuckDBConfig(db_path=":memory:", iceberg={}))) as connector:
        with connector.exclusive_connection() as connection:
            assert connection.execute("SELECT current_setting('enable_external_access')").fetchone() == (False,)


def test_iceberg_requires_explicit_external_access(db_path):
    config = DuckDBConfig(
        db_path=db_path,
        enable_external_access=False,
        iceberg={"catalog_uri": "https://catalog.invalid", "warehouse": "w"},
    )
    connector = DuckdbConnector(config)
    with pytest.raises(DatusException, match="DuckDB Iceberg requires enable_external_access: true") as exc_info:
        connector.connect()
    assert exc_info.value.code is ErrorCode.DB_CONNECTION_FAILED
    assert connector.connection is None


def test_connect_preserves_non_lock_io_error(db_path, monkeypatch):
    _fake_duckdb_engine(monkeypatch)
    error = duckdb.IOException(f'IO Error: Could not open file "{db_path}": Permission denied')
    monkeypatch.setattr(duckdb, "connect", Mock(side_effect=error))
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path))

    with pytest.raises(DatusException) as exc_info:
        connector.connect()

    assert exc_info.value.code is ErrorCode.DB_CONNECTION_FAILED
    assert exc_info.value.__cause__ is error


def test_database_name_visible_across_threads(tmp_path):
    """The file-stem database name must survive a cross-thread read.

    ``database_name`` is ContextVar-backed; ``__init__`` must populate the
    context-independent default so a connector built in a worker thread
    (startup schema init / CLI ``_init_connection``) and cached still reports
    its name when read from the main thread. See the matching SQLite test for
    the full rationale.
    """
    from concurrent.futures import ThreadPoolExecutor

    db_file = str(tmp_path / "warehouse.duckdb")
    with ThreadPoolExecutor(max_workers=1) as ex:
        connector = ex.submit(lambda: DuckdbConnector(DuckDBConfig(db_path=db_file))).result()
    try:
        assert connector.database_name == "warehouse"
    finally:
        connector.close()


def test_in_memory_default_database_is_empty():
    """In-memory DuckDB must not derive a bogus ``:memory:`` database name.

    ``file_stem_from_uri(":memory:")`` yields ``":memory:"`` (no file stem to
    strip), but DuckDB names the in-memory database ``memory``. Pinning the
    connector to ``":memory:"`` made every metadata query filter on a name that
    matches no database, so ``catalog/list`` returned an empty list. Leaving the
    default empty lets listing fall back to enumerating all attached databases.
    """
    connector = DuckdbConnector(DuckDBConfig(db_path=":memory:"))
    try:
        assert connector.database_name == ""
        # get_databases() must surface the real in-memory database name.
        assert "memory" in connector.get_databases()
    finally:
        connector.close()


def test_coexist_with_sqlalchemy_duckdb_engine(db_path):
    """Regression: a second connection via SQLAlchemy+duckdb_engine on the same
    file in the same process must succeed. Pre-fix, DuckDB rejected it with
    'Can't open a connection to same database file with a different configuration'.
    """
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path))
    connector.connect()
    connector.connection.execute("CREATE TABLE t(x INT)")
    connector.connection.execute("INSERT INTO t VALUES (1)")

    engine = sqlalchemy.create_engine(f"duckdb:///{db_path}", poolclass=StaticPool)
    try:
        raw = engine.raw_connection()
        cur = raw.cursor()
        cur.execute("SELECT COUNT(*) FROM t")
        assert cur.fetchone()[0] == 1
        raw.close()
    finally:
        engine.dispose()
        connector.close()


def test_falls_back_when_duckdb_engine_missing(db_path, monkeypatch):
    """If duckdb_engine isn't installed, connect() falls back to a bare
    duckdb.connect(self.db_path) without aligning custom_user_agent."""
    monkeypatch.setitem(sys.modules, "duckdb_engine", None)

    seen_kwargs: dict = {}
    original_connect = duckdb.connect

    def spy_connect(path, **kwargs):
        seen_kwargs.update(kwargs)
        return original_connect(path, **kwargs)

    monkeypatch.setattr(duckdb, "connect", spy_connect)

    connector = DuckdbConnector(DuckDBConfig(db_path=db_path))
    connector.connect()
    try:
        assert isinstance(connector.connection, duckdb.DuckDBPyConnection)
        # Fallback path must NOT pass a config dict.
        assert "config" not in seen_kwargs
    finally:
        connector.close()


def test_connect_passes_read_only(db_path, monkeypatch):
    _fake_duckdb_engine(monkeypatch)
    seen_kwargs: dict = {}

    class FakeConnection:
        def execute(self, *_args, **_kwargs):
            return self

        def close(self):
            pass

    def spy_connect(path, **kwargs):
        seen_kwargs["path"] = path
        seen_kwargs.update(kwargs)
        return FakeConnection()

    monkeypatch.setattr(duckdb, "connect", spy_connect)

    connector = DuckdbConnector(DuckDBConfig(db_path=db_path, read_only=True))
    connector.connect()
    try:
        assert seen_kwargs["path"] == db_path
        assert seen_kwargs["read_only"] is True
    finally:
        connector.close()


def test_execute_query_arrow_counts_rows(db_path):
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path))
    connector.execute_ddl("CREATE TABLE t AS SELECT 1 AS x UNION ALL SELECT 2 AS x")

    result = connector.execute_query("SELECT * FROM t ORDER BY x", result_format="arrow")

    try:
        assert result.success is True
        assert result.row_count == 2
        assert result.sql_return.num_rows == 2
    finally:
        connector.close()


def test_connect_sets_up_iceberg_catalog(monkeypatch):
    _fake_duckdb_engine(monkeypatch)
    executed: list[str] = []

    class FakeConnection:
        def execute(self, sql):
            executed.append(sql)
            return self

        def close(self):
            pass

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: FakeConnection())

    connector = DuckdbConnector(
        DuckDBConfig(
            db_path=":memory:",
            enable_external_access=True,
            iceberg={
                "catalog_alias": "lake",
                "catalog_uri": "http://127.0.0.1:8181",
                "warehouse": "s3://warehouse/",
                "s3_endpoint": "http://127.0.0.1:9000",
                "s3_access_key_id": "admin",
                "s3_secret_access_key": "password",
                "s3_url_style": "path",
            },
        )
    )
    connector.connect()
    try:
        assert "LOAD httpfs" in executed
        assert "LOAD iceberg" in executed
        assert any("CREATE OR REPLACE SECRET datus_s3" in sql for sql in executed)
        assert any("ATTACH 's3://warehouse/' AS lake" in sql for sql in executed)
        assert any("READ_ONLY false" in sql for sql in executed)
    finally:
        connector.close()


def test_connect_sets_up_iceberg_catalog_infers_ssl_from_https_endpoint(monkeypatch):
    _fake_duckdb_engine(monkeypatch)
    executed: list[str] = []

    class FakeConnection:
        def execute(self, sql):
            executed.append(sql)
            return self

        def close(self):
            pass

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: FakeConnection())

    connector = DuckdbConnector(
        DuckDBConfig(
            db_path=":memory:",
            enable_external_access=True,
            iceberg={
                "catalog_alias": "lake",
                "catalog_uri": "http://127.0.0.1:8181",
                "warehouse": "s3://warehouse/",
                "s3_endpoint": "https://s3.example.com",
                "s3_access_key_id": "admin",
                "s3_secret_access_key": "password",
            },
        )
    )
    connector.connect()
    try:
        secret_sql = next(sql for sql in executed if "CREATE OR REPLACE SECRET datus_s3" in sql)
        assert "ENDPOINT 's3.example.com'" in secret_sql
        assert "USE_SSL true" in secret_sql
    finally:
        connector.close()


def test_iceberg_execute_ddl_rewrites_create_or_replace_table(monkeypatch):
    _fake_duckdb_engine(monkeypatch)
    executed: list[str] = []

    class FakeConnection:
        def execute(self, sql):
            executed.append(sql)
            if sql.startswith("CREATE OR REPLACE TABLE"):
                raise RuntimeError("CREATE OR REPLACE not supported in DuckDB-Iceberg")
            return self

        def close(self):
            pass

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: FakeConnection())

    connector = DuckdbConnector(
        DuckDBConfig(
            db_path=":memory:",
            enable_external_access=True,
            iceberg={
                "catalog_alias": "lake",
                "catalog_uri": "http://127.0.0.1:8181",
                "warehouse": "s3://warehouse/",
            },
        )
    )

    result = connector.execute_ddl("CREATE OR REPLACE TABLE lake.ws.table AS SELECT 1 AS x")

    try:
        assert result.success is True
        assert executed[-3:] == [
            "BEGIN",
            "DROP TABLE IF EXISTS lake.ws.table;\nCREATE TABLE lake.ws.table AS SELECT 1 AS x",
            "COMMIT",
        ]
    finally:
        connector.close()


def test_iceberg_execute_ddl_rewrites_quoted_create_or_replace_table(monkeypatch):
    _fake_duckdb_engine(monkeypatch)
    executed: list[str] = []

    class FakeConnection:
        def execute(self, sql):
            executed.append(sql)
            if sql.startswith("CREATE OR REPLACE TABLE"):
                raise RuntimeError("CREATE OR REPLACE not supported in DuckDB-Iceberg")
            return self

        def close(self):
            pass

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: FakeConnection())

    connector = DuckdbConnector(
        DuckDBConfig(
            db_path=":memory:",
            enable_external_access=True,
            iceberg={
                "catalog_alias": "lake",
                "catalog_uri": "http://127.0.0.1:8181",
                "warehouse": "s3://warehouse/",
            },
        )
    )

    result = connector.execute_ddl('CREATE OR REPLACE TABLE "lake"."raw"."my-table" AS SELECT 1 AS x')

    try:
        assert result.success is True
        assert executed[-3:] == [
            "BEGIN",
            'DROP TABLE IF EXISTS "lake"."raw"."my-table";\nCREATE TABLE "lake"."raw"."my-table" AS SELECT 1 AS x',
            "COMMIT",
        ]
    finally:
        connector.close()


def test_iceberg_execute_ddl_rewrite_rolls_back_on_create_failure(monkeypatch):
    _fake_duckdb_engine(monkeypatch)
    executed: list[str] = []

    class FakeConnection:
        def execute(self, sql):
            executed.append(sql)
            if sql.startswith("CREATE OR REPLACE TABLE"):
                raise RuntimeError("CREATE OR REPLACE not supported in DuckDB-Iceberg")
            if sql.startswith("DROP TABLE IF EXISTS"):
                raise RuntimeError("create failed")
            return self

        def close(self):
            pass

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: FakeConnection())

    connector = DuckdbConnector(
        DuckDBConfig(
            db_path=":memory:",
            enable_external_access=True,
            iceberg={
                "catalog_alias": "lake",
                "catalog_uri": "http://127.0.0.1:8181",
                "warehouse": "s3://warehouse/",
            },
        )
    )

    result = connector.execute_ddl("CREATE OR REPLACE TABLE lake.ws.table AS SELECT invalid")

    try:
        assert result.success is False
        assert "original error: CREATE OR REPLACE not supported in DuckDB-Iceberg" in result.error
        assert "rewrite error: create failed" in result.error
        assert executed[-1] == "ROLLBACK"
    finally:
        connector.close()


def test_load_extension_reports_initial_load_error_when_retry_fails():
    class FakeConnection:
        def execute(self, sql):
            if sql == "LOAD httpfs":
                raise RuntimeError("read-only extension directory")
            if sql == "INSTALL httpfs":
                raise RuntimeError("install failed")
            return self

    connector = DuckdbConnector(DuckDBConfig(db_path=":memory:"))
    connector.connection = FakeConnection()

    with pytest.raises(RuntimeError, match="initial LOAD error: read-only extension directory"):
        connector._load_extension("httpfs")


def test_connect_sets_up_iceberg_catalog_with_credential_chain(monkeypatch):
    _fake_duckdb_engine(monkeypatch)
    executed: list[str] = []

    class FakeConnection:
        def execute(self, sql):
            executed.append(sql)
            return self

        def close(self):
            pass

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: FakeConnection())

    connector = DuckdbConnector(
        DuckDBConfig(
            db_path=":memory:",
            enable_external_access=True,
            iceberg={
                "catalog_alias": "lake",
                "catalog_uri": "http://127.0.0.1:8181",
                "warehouse": "s3://example-datus-demo/warehouse/",
                "s3_provider": "credential_chain",
                "s3_region": "us-east-1",
            },
        )
    )
    connector.connect()
    try:
        secret_sql = next(sql for sql in executed if "CREATE OR REPLACE SECRET datus_s3" in sql)
        assert "PROVIDER credential_chain" in secret_sql
        assert "REGION 'us-east-1'" in secret_sql
        assert "USE_SSL true" in secret_sql
        assert "KEY_ID" not in secret_sql
        assert "SECRET '" not in secret_sql
        assert any("ATTACH 's3://example-datus-demo/warehouse/' AS lake" in sql for sql in executed)
    finally:
        connector.close()


def test_iceberg_rejects_invalid_s3_provider(monkeypatch):
    _fake_duckdb_engine(monkeypatch)

    class FakeConnection:
        def execute(self, _sql):
            return self

        def close(self):
            pass

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: FakeConnection())

    connector = DuckdbConnector(
        DuckDBConfig(
            db_path=":memory:",
            enable_external_access=True,
            iceberg={
                "catalog_alias": "lake",
                "catalog_uri": "http://127.0.0.1:8181",
                "warehouse": "s3://warehouse/",
                "s3_provider": "credential_chain; DROP SECRET datus_s3",
            },
        )
    )

    with pytest.raises(DatusException, match="s3_provider"):
        connector.connect()


def test_connect_sets_up_iceberg_catalog_with_oauth_secret(monkeypatch):
    _fake_duckdb_engine(monkeypatch)
    executed: list[str] = []

    class FakeConnection:
        def execute(self, sql):
            executed.append(sql)
            return self

        def close(self):
            pass

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: FakeConnection())

    connector = DuckdbConnector(
        DuckDBConfig(
            db_path=":memory:",
            enable_external_access=True,
            iceberg={
                "catalog_alias": "lake",
                "catalog_uri": "https://catalog.example.com",
                "warehouse": "public_catalog",
                "client_id": "lakehouse_user",
                "client_secret": "user-secret",
                "oauth2_server_uri": "https://catalog.example.com/oauth/tokens",
                "access_delegation_mode": "vended_credentials",
            },
        )
    )
    connector.connect()
    try:
        secret_sql = next(sql for sql in executed if "CREATE OR REPLACE SECRET datus_iceberg" in sql)
        assert "TYPE iceberg" in secret_sql
        assert "CLIENT_ID 'lakehouse_user'" in secret_sql
        assert "CLIENT_SECRET 'user-secret'" in secret_sql
        assert "OAUTH2_SERVER_URI 'https://catalog.example.com/oauth/tokens'" in secret_sql
        attach_sql = next(sql for sql in executed if "ATTACH 'public_catalog' AS lake" in sql)
        assert "SECRET datus_iceberg" in attach_sql
        assert "ACCESS_DELEGATION_MODE 'vended_credentials'" in attach_sql
        assert "AUTHORIZATION_TYPE none" not in attach_sql
    finally:
        connector.close()


def test_iceberg_create_secret_false_without_secret_name_does_not_attach_uncreated_secret(monkeypatch):
    _fake_duckdb_engine(monkeypatch)
    executed: list[str] = []

    class FakeConnection:
        def execute(self, sql):
            executed.append(sql)
            return self

        def close(self):
            pass

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: FakeConnection())

    connector = DuckdbConnector(
        DuckDBConfig(
            db_path=":memory:",
            enable_external_access=True,
            iceberg={
                "catalog_alias": "lake",
                "catalog_uri": "https://catalog.example.com",
                "warehouse": "public_catalog",
                "client_id": "lakehouse_user",
                "client_secret": "user-secret",
                "create_iceberg_secret": False,
            },
        )
    )
    connector.connect()
    try:
        assert not any("CREATE OR REPLACE SECRET datus_iceberg" in sql for sql in executed)
        attach_sql = next(sql for sql in executed if "ATTACH 'public_catalog' AS lake" in sql)
        assert "SECRET datus_iceberg" not in attach_sql
        assert "AUTHORIZATION_TYPE none" in attach_sql
    finally:
        connector.close()


def test_iceberg_create_secret_false_uses_explicit_existing_secret(monkeypatch):
    _fake_duckdb_engine(monkeypatch)
    executed: list[str] = []

    class FakeConnection:
        def execute(self, sql):
            executed.append(sql)
            return self

        def close(self):
            pass

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: FakeConnection())

    connector = DuckdbConnector(
        DuckDBConfig(
            db_path=":memory:",
            enable_external_access=True,
            iceberg={
                "catalog_alias": "lake",
                "catalog_uri": "https://catalog.example.com",
                "warehouse": "public_catalog",
                "secret_name": "existing_iceberg_secret",
                "create_iceberg_secret": False,
            },
        )
    )
    connector.connect()
    try:
        assert not any("CREATE OR REPLACE SECRET existing_iceberg_secret" in sql for sql in executed)
        attach_sql = next(sql for sql in executed if "ATTACH 'public_catalog' AS lake" in sql)
        assert "SECRET existing_iceberg_secret" in attach_sql
    finally:
        connector.close()


def test_iceberg_explicit_secret_name_without_credentials_does_not_attach_uncreated_secret(monkeypatch):
    _fake_duckdb_engine(monkeypatch)
    executed: list[str] = []

    class FakeConnection:
        def execute(self, sql):
            executed.append(sql)
            return self

        def close(self):
            pass

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: FakeConnection())

    connector = DuckdbConnector(
        DuckDBConfig(
            db_path=":memory:",
            enable_external_access=True,
            iceberg={
                "catalog_alias": "lake",
                "catalog_uri": "https://catalog.example.com",
                "warehouse": "public_catalog",
                "secret_name": "uncreated_secret",
            },
        )
    )
    connector.connect()
    try:
        assert not any("CREATE OR REPLACE SECRET uncreated_secret" in sql for sql in executed)
        attach_sql = next(sql for sql in executed if "ATTACH 'public_catalog' AS lake" in sql)
        assert "SECRET uncreated_secret" not in attach_sql
        assert "AUTHORIZATION_TYPE none" in attach_sql
    finally:
        connector.close()


def test_iceberg_rejects_invalid_catalog_alias(monkeypatch):
    _fake_duckdb_engine(monkeypatch)

    class FakeConnection:
        def execute(self, _sql):
            return self

        def close(self):
            pass

    monkeypatch.setattr(duckdb, "connect", lambda *args, **kwargs: FakeConnection())

    connector = DuckdbConnector(
        DuckDBConfig(
            db_path=":memory:",
            enable_external_access=True,
            iceberg={
                "catalog_alias": "bad-name",
                "catalog_uri": "http://127.0.0.1:8181",
                "warehouse": "s3://warehouse/",
            },
        )
    )
    with pytest.raises(Exception, match="Failed to establish connection"):
        connector.connect()


@pytest.mark.parametrize(
    "sql, timeout, expected_error",
    [
        ("SHOW TABLES", 1, "SELECT"),
        ("EXPLAIN SELECT 1", 1, "SELECT"),
        ("CREATE TABLE should_not_exist (id INT)", 1, "SELECT"),
        ("SELECT 1; CREATE TABLE should_not_exist (id INT); SELECT 42", 1, "single SELECT"),
        (r"SELECT '\'; CREATE TABLE should_not_exist (id INT); SELECT '\'", 1, "single SELECT"),
        ("SELECT 1", 0, "positive integer"),
        ("SELECT 1", -1, "positive integer"),
        ("SELECT 1", True, "positive integer"),
    ],
)
def test_execute_query_timeout_rejects_non_select_and_invalid_values(sql, timeout, expected_error):
    connector = DuckdbConnector(DuckDBConfig(db_path=":memory:"))
    try:
        result = connector.execute_query(sql, result_format="list", query_timeout_seconds=timeout)
        assert result.success is False
        assert expected_error in result.error
        tables = connector.execute_query("SHOW TABLES", result_format="list")
        assert tables.success is True
        assert tables.sql_return == []
    finally:
        connector.close()


@pytest.mark.timeout(8)
def test_execute_query_timeout_propagates_timeout_error_and_recovers():
    connector = DuckdbConnector(DuckDBConfig(db_path=":memory:"))
    sql = "SELECT SUM(sin(i)) FROM range(1000000000) AS t(i)"
    try:
        connector.connect()
        connection = connector.connection
        timed_out = connector.execute_query(sql, result_format="list", query_timeout_seconds=1)
        assert timed_out.success is False
        assert "Interrupted" in timed_out.error
        assert timed_out.error_code == "500007"
        assert timed_out.sql_query == sql

        recovered = connector.execute_query(
            r"SELECT '\' AS slash, ';' AS semi; -- trailing comment", result_format="list", query_timeout_seconds=2
        )
        assert recovered.success is True
        assert recovered.sql_return == [{"slash": "\\", "semi": ";"}]
        assert connector.connection is connection
    finally:
        connector.close()


@pytest.mark.timeout(8)
@pytest.mark.parametrize(
    "sql, expected_rows",
    [("SELECT SUM(sin(i)) FROM range(100000000) AS t(i)", None), ("SELECT 1", [(1,)])],
    ids=["retry-interrupts-slow-query", "discard-late-rows"],
)
def test_duckdb_handles_an_interrupt_issued_before_native_execution(sql, expected_rows):
    connector = DuckdbConnector(DuckDBConfig(db_path=":memory:"))
    first_interrupt = threading.Event()
    fetch_finished = threading.Event()
    interrupt_calls = []
    fetched_rows = []

    class DelayedCursor:
        def __init__(self, cursor):
            self.native = cursor

        def execute(self, statement):
            if statement == sql and not first_interrupt.wait(timeout=2):
                raise AssertionError("The first interrupt did not arrive before execution")
            result = self.native.execute(statement)
            return self if statement == sql and expected_rows is not None else result

        def fetchall(self):
            rows = self.native.fetchall()
            fetched_rows.extend(rows)
            fetch_finished.set()
            return rows

        @property
        def description(self):
            return self.native.description

        def interrupt(self):
            interrupt_calls.append(True)
            if expected_rows is not None and first_interrupt.is_set():
                # Keep retries from racing the quick query under a slow scheduler.
                fetch_finished.wait(timeout=2)
            self.native.interrupt()
            first_interrupt.set()

        def close(self):
            self.native.close()

    class DelayedConnection:
        def __init__(self, connection):
            self.native = connection

        def execute(self, statement):
            return self.native.execute(statement)

        def cursor(self):
            return DelayedCursor(self.native.cursor())

        def close(self):
            self.native.close()

    try:
        connector.connect()
        connector.connection = DelayedConnection(connector.connection)
        timed_out = connector.execute_query(
            sql,
            result_format="arrow" if expected_rows is None else "list",
            query_deadline_monotonic=time.monotonic() + 0.25,
        )
        assert timed_out.success is False
        assert timed_out.error_code == "500007"
        if expected_rows is None:
            assert "Interrupted" in timed_out.error
            assert len(interrupt_calls) >= 2
        else:
            assert fetched_rows == expected_rows
        recovered = connector.execute_query("SELECT 42 AS answer", result_format="arrow")
        assert recovered.success is True
        assert recovered.sql_return.to_pylist() == [{"answer": 42}]
    finally:
        connector.close()


def test_close_after_use_preserves_outer_session_and_stream_lifetime(db_path):
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path, close_after_use=True))
    with connector.exclusive_connection() as session:
        session.execute("BEGIN")
        session.execute("CREATE TABLE items AS SELECT * FROM range(5)")
        assert connector.get_tables() == ["smoke.main.items"]
        assert connector.connection is session
        session.execute("COMMIT")
    assert connector.connection is None
    batches = connector.iter_query_batches("SELECT * FROM items", batch_size=2)
    try:
        assert next(batches).num_rows == 2
        assert next(batches).to_pylist() == [{"range": 2}, {"range": 3}]
    finally:
        batches.close()
    assert connector.connection is None
    with pytest.raises(duckdb.Error), connector.exclusive_connection() as session:
        session.execute("SELECT * FROM missing_table")
    assert connector.connection is None


def test_close_after_use_does_not_discard_memory_databases():
    connector = DuckdbConnector(DuckDBConfig(db_path=":memory:", close_after_use=True, read_only_queries=True))
    try:
        assert connector.execute_ddl("CREATE TABLE items(i INT)").success is True
        assert connector.get_tables() == ["memory.main.items"]
    finally:
        connector.close()


def test_close_after_use_wait_timeout_does_not_close_another_operation(db_path):
    from concurrent.futures import ThreadPoolExecutor

    connector = DuckdbConnector(DuckDBConfig(db_path=db_path, close_after_use=True))
    with ThreadPoolExecutor(max_workers=1) as pool, connector.exclusive_connection() as session:
        pending = pool.submit(connector.execute_query, "SELECT 1", query_deadline_monotonic=time.monotonic() + 0.1)
        assert pending.result(timeout=3).error_code == ErrorCode.DB_EXECUTION_TIMEOUT.code
        assert session.execute("SELECT 42").fetchone() == (42,)
    assert connector.connection is None


@pytest.mark.timeout(8)
def test_close_after_use_releases_file_after_interrupted_query(db_path):
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path, close_after_use=True))
    result = connector.execute_query("SELECT SUM(sin(i)) FROM range(1000000000) AS t(i)", query_timeout_seconds=1)
    assert result.error_code == ErrorCode.DB_EXECUTION_TIMEOUT.code
    with duckdb.connect(db_path, read_only=True) as reader:
        assert reader.execute("SELECT 1").fetchone() == (1,)
    assert connector.execute_query("SELECT 42 AS n", "list").sql_return == [{"n": 42}]


def test_file_lock_retries_only_open_and_executes_write_once(db_path, monkeypatch):
    original = duckdb.connect
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path, close_after_use=True))
    assert connector.execute_ddl("CREATE TABLE events(n INT)").success is True
    waits = []

    def flaky_connect(path, **kwargs):
        if len(waits) < 2:
            raise duckdb.IOException(
                f'IO Error: Could not set lock on file "{path}": Conflicting lock is held in PID 1.'
            )
        return original(path, **kwargs)

    monkeypatch.setattr(duckdb, "connect", flaky_connect)
    global_sleep = time.sleep
    monkeypatch.setattr("datus.tools.db_tools.duckdb_connector._sleep", waits.append)
    assert time.sleep is global_sleep
    assert connector.execute_insert("INSERT INTO events VALUES (1)").success is True
    assert len(waits) == 2
    assert 0 < waits[0] <= 0.1 and 0 < waits[1] <= 0.2
    assert connector.execute_query("SELECT * FROM events", "list").sql_return == [{"n": 1}]


def test_file_lock_respects_short_query_deadline_and_never_upgrades_read_only(db_path, monkeypatch):
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path, close_after_use=True, read_only=True))
    busy = duckdb.IOException(f'IO Error: Could not set lock on file "{db_path}": Conflicting lock is held in PID 1.')
    open_db = Mock(side_effect=busy)
    monkeypatch.setattr(duckdb, "connect", open_db)
    result = connector.execute_query("SELECT 1", "list", query_deadline_monotonic=time.monotonic() + 0.03)
    assert result.error_code == ErrorCode.DB_EXECUTION_TIMEOUT.code
    assert open_db.call_count == 1
    open_db.side_effect = duckdb.IOException("IO Error: Permission denied")
    assert connector.execute_insert("INSERT INTO items VALUES (1)").success is False
    assert open_db.call_count == 2
    assert open_db.call_args.kwargs["read_only"] is True


@pytest.mark.parametrize("switch", ["SET schema = 'analytics'", "SET schema='analytics'"])
def test_reopen_after_dropping_current_schema(db_path, switch):
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path, close_after_use=True))
    assert connector.execute_ddl("CREATE SCHEMA analytics").success is True
    assert connector.execute_content_set(switch).success is True
    assert connector.execute_ddl("CREATE TABLE orders(id INT)").success is True
    assert connector.get_tables() == ["smoke.analytics.orders"]
    assert connector.execute_ddl("DROP SCHEMA analytics CASCADE").success is True
    assert connector.schema_name == "main"
    assert connector.execute_query("SELECT current_schema() AS s", "list").sql_return == [{"s": "main"}]
    assert connector.execute_content_set("SET schema='main'").success is True
    invalid = DuckdbConnector(DuckDBConfig(db_path=db_path, close_after_use=True, schema_name="analytics"))
    with pytest.raises(DatusException) as exc:
        invalid.connect()
    assert exc.value.code is ErrorCode.DB_CONNECTION_FAILED
    assert invalid.connection is None


@pytest.mark.parametrize("reselect", [False, True])
def test_reopen_after_external_writer_drops_runtime_schema(db_path, reselect):
    with duckdb.connect(db_path) as writer:
        writer.execute("CREATE SCHEMA base; CREATE SCHEMA analytics; CREATE TABLE base.orders AS SELECT 1 AS id")
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path, close_after_use=True, schema_name="base"))
    assert connector.execute_content_set("SET schema='analytics'").success is True
    with duckdb.connect(db_path) as writer:
        writer.execute("DROP SCHEMA analytics")
    if reselect:
        assert connector.execute_content_set("SET schema='main'").success is True
        assert connector.schema_name == "main"
    else:
        assert connector.execute_query("SELECT id FROM base.orders", "list").sql_return == [{"id": 1}]
        assert connector.schema_name == "base"
        assert connector.execute_query("SELECT id FROM orders", "list").sql_return == [{"id": 1}]
    assert connector.connection is None


def test_reopen_never_falls_back_for_unverified_schema(db_path):
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path, close_after_use=True))
    assert connector.execute_ddl("CREATE TABLE orders AS SELECT 1 AS id").success is True
    connector.switch_context(schema_name="missing")
    with pytest.raises(DatusException, match="missing"):
        connector.connect()
    assert connector.connection is None


def test_read_routing_keeps_metadata_queries_and_streams_read_only(db_path, monkeypatch):
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path, close_after_use=True, read_only_queries=True))
    assert connector.execute_ddl("CREATE TABLE items AS SELECT 1 AS n").success is True
    original = duckdb.connect
    modes = []

    def record_open(path, **options):
        modes.append(options["read_only"])
        return original(path, **options)

    monkeypatch.setattr(duckdb, "connect", record_open)
    connector.connect()
    assert connector.test_connection() is True
    assert connector.get_tables() == ["smoke.main.items"]
    assert connector.get_tables_with_ddl()[0]["table_name"] == "items"
    assert connector.execute_query(
        "/* preview */ WITH x AS (SELECT * FROM items) SELECT n FROM x", "list"
    ).sql_return == [{"n": 1}]
    assert connector.execute_query("EXPLAIN SELECT * FROM items", "list").success is True
    assert connector.execute_query("DESCRIBE items", "list").success is True
    assert connector.execute_queries(["SHOW TABLES", "SELECT n FROM items"])[1] == [{"n": 1}]
    assert [batch.to_pylist() for batch in connector.iter_query_batches("SELECT n FROM items")] == [[{"n": 1}]]
    assert modes == [True] * 9
    assert connector.connection is None

    with connector.guarded_read_scope():
        assert connector.execute_query("EXPLAIN SELECT * FROM items", "list").success is True
        assert connector.execute_query("SELECT n FROM items", "list").sql_return == [{"n": 1}]
    assert modes == [True] * 10
    assert connector.connection is None


def test_read_routing_writes_and_mixed_batches_use_one_writable_session(db_path):
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path, close_after_use=True, read_only_queries=True))
    assert connector.execute_ddl("CREATE TABLE items(n INT)").success is True
    assert connector.execute_insert("INSERT INTO items VALUES (1)").success is True
    assert connector.execute_update("UPDATE items SET n=2").success is True
    assert connector.execute_delete("DELETE FROM items").success is True
    assert connector.execute_query("INSERT INTO items VALUES (3) RETURNING n", "list").sql_return == [{"n": 3}]
    assert connector.execute_queries(["SELECT n FROM items", "UPDATE items SET n=4", "SELECT n FROM items"])[-1] == [
        {"n": 4}
    ]
    with connector.exclusive_connection() as session:
        session.execute("BEGIN")
        assert connector.get_tables() == ["smoke.main.items"]
        session.execute("INSERT INTO items VALUES (5)")
        session.execute("COMMIT")
    assert connector.execute_query("SELECT n FROM items ORDER BY n", "list").sql_return == [{"n": 4}, {"n": 5}]
    assert connector.connection is None


def test_read_routing_never_replays_a_failed_read_as_a_write(db_path):
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path, close_after_use=True, read_only_queries=True))
    assert connector.execute_ddl("CREATE SEQUENCE seq").success is True
    # A SELECT with persistent side effects must fail on the read-only handle.
    assert connector.execute_query("SELECT nextval('seq')", "list").success is False
    with connector.exclusive_connection() as session:
        assert session.execute("SELECT nextval('seq')").fetchone() == (1,)


def test_read_routing_never_overrides_an_explicit_read_only_binding(db_path):
    with duckdb.connect(db_path) as db:
        db.execute("CREATE TABLE items(n INT)")
    connector = DuckdbConnector(
        DuckDBConfig(db_path=db_path, read_only=True, close_after_use=True, read_only_queries=True)
    )
    assert connector.execute_insert("INSERT INTO items VALUES (1)").success is False
    assert connector.execute_query("SELECT * FROM items", "list").sql_return == []


@pytest.mark.parametrize("options", [{"close_after_use": True}, {"read_only_queries": True}])
def test_read_routing_requires_both_options(db_path, options):
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path, **options))
    try:
        assert connector.execute_ddl("CREATE SEQUENCE seq").success is True
        assert connector.execute_query("SELECT nextval('seq') AS n", "list").sql_return == [{"n": 1}]
    finally:
        connector.close()


def test_read_routing_preserves_new_database_initialization(db_path):
    from pathlib import Path

    connector = DuckdbConnector(DuckDBConfig(db_path=db_path, close_after_use=True, read_only_queries=True))
    assert connector.execute_query("SELECT 1", "list").success is False
    assert not Path(db_path).exists()
    connector.connect()
    assert connector.connection is None
    assert connector.execute_query("SELECT current_setting('access_mode') AS mode", "list").sql_return == [
        {"mode": "read_only"}
    ]


def test_read_routing_retries_without_promoting_readers(db_path, monkeypatch):
    connector = DuckdbConnector(DuckDBConfig(db_path=db_path, close_after_use=True, read_only_queries=True))
    connector.connect()
    busy = duckdb.IOException(f'IO Error: Could not set lock on file "{db_path}": Conflicting lock is held in PID 1.')
    open_db = Mock(side_effect=busy)
    monkeypatch.setattr(duckdb, "connect", open_db)
    global_sleep = time.sleep
    monkeypatch.setattr("datus.tools.db_tools.duckdb_connector._sleep", lambda _: None)
    assert time.sleep is global_sleep
    result = connector.execute_query("SELECT 1", "list")
    assert result.error_code == ErrorCode.DB_FILE_LOCKED.code
    assert [call.kwargs["read_only"] for call in open_db.call_args_list] == [True] * 5
