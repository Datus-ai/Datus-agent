"""Databricks SQL Warehouse regression through the Agent's execute_sql tool."""

import csv
import io
import logging
import os
import time
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest

from tests.nightly_requirements import require_opt_in_env

pytestmark = [pytest.mark.integration, pytest.mark.regression]

_RESOURCE_UNAVAILABLE = "BAD_REQUEST: Cannot create the resource, please try again later."


def connect_warehouse(sql, config):
    """Retry only session allocation. Cursor creation and all SQL stay outside this loop."""
    delays = iter((5, 15))
    while True:
        try:
            return sql.connect(
                server_hostname=config.host,
                http_path=config.resolved_http_path(),
                access_token=config.access_token.get_secret_value(),
                catalog=config.catalog,
                schema=config.schema_name,
            )
        except sql.exc.RequestError as exc:
            # Subclasses include UnsafeToRetryError and non-recoverable network failures.
            if type(exc) is not sql.exc.RequestError or _RESOURCE_UNAVAILABLE not in str(exc):
                raise
            delay = next(delays, None)
            if delay is None:
                raise
            logging.getLogger(__name__).warning("Databricks session allocation failed. Retrying in %ds.", delay)
            time.sleep(delay)


@pytest.fixture(scope="module")
def warehouse_config():
    # Collect the four cases without cloud dependencies. Require opt-in before any live setup.
    require_opt_in_env("ADAPTERS_DATABRICKS", "tests/integration/adapters/README.md")
    from datus_databricks import DatabricksConfig

    return DatabricksConfig(
        host=os.environ["DATABRICKS_HOST"],
        warehouse_id=os.environ["DATABRICKS_WAREHOUSE_ID"],
        auth_mode=os.getenv("DATABRICKS_AUTH_MODE") or "access_token",
        access_token=os.environ["DATABRICKS_TOKEN"],
        catalog="samples",
        schema="tpcds_sf1",
    )


@pytest.fixture(scope="module")
def native_cursor(warehouse_config):
    from databricks import sql

    with connect_warehouse(sql, warehouse_config) as conn, conn.cursor() as cursor:
        yield cursor


@pytest.fixture
def db_tool(warehouse_config):
    from datus_databricks import DatabricksConnector

    from datus.tools.func_tool.database import DBFuncTool

    with closing(DatabricksConnector(warehouse_config)) as connector:
        yield DBFuncTool(connector)


@pytest.fixture
def writable_namespace(tmp_path, db_tool):
    from datus_db_testkit.environments import cleanup, start

    if not os.getenv("DATABRICKS_CATALOG"):
        pytest.fail("Set DATABRICKS_CATALOG to a writable test catalog for Delta MERGE")
    root = Path(os.environ["DATUS_TESTKIT_ROOT"]).resolve()
    run_id = f"agent-{uuid4().hex}"
    directory, state = start(root, tmp_path, "databricks", run_id, profile="default")
    try:
        quote = db_tool.connector.quote_identifier
        variables = state["variables"]
        yield f"{quote(variables['CATALOG'])}.{quote(variables['SCHEMA'])}"
    finally:
        cleanup(directory, run_id)


def assert_matches_warehouse(db_tool, native_cursor, statement):
    native_cursor.execute(statement)
    columns = [column[0] for column in native_cursor.description]
    expected = [[str(value) for value in row] for row in native_cursor.fetchall()]
    result = db_tool.execute_sql(statement)
    assert result.success == 1, result.error
    payload = result.result
    assert payload["original_columns"] == columns
    assert payload["original_rows"] == len(expected)
    reader = csv.DictReader(io.StringIO(payload["compressed_data"]))
    assert [[row[name] for name in columns] for row in reader] == expected
    return expected


def test_tpcds_customers_with_above_average_returns(db_tool, native_cursor):
    # TPC-DS Q1 (Apache Spark): https://github.com/apache/spark/blob/master/sql/core/src/test/resources/tpcds/q1.sql
    # Bound the sorted result to fit the tool's uncompressed preview.
    rows = assert_matches_warehouse(
        db_tool,
        native_cursor,
        """
        WITH returns AS (
            SELECT sr_customer_sk, sr_store_sk, SUM(sr_return_amt) AS total
            FROM store_returns JOIN date_dim ON sr_returned_date_sk = d_date_sk
            WHERE d_year = 2000
            GROUP BY sr_customer_sk, sr_store_sk
        )
        SELECT c_customer_id
        FROM returns r JOIN store ON r.sr_store_sk = s_store_sk
        JOIN customer ON r.sr_customer_sk = c_customer_sk
        WHERE s_state = 'TN' AND total > (
            SELECT 1.2 * AVG(peer.total) FROM returns peer WHERE peer.sr_store_sk = r.sr_store_sk
        )
        ORDER BY c_customer_id LIMIT 5
        """,
    )
    assert len(rows) == 5


def test_qualify_ranks_within_each_group(db_tool, native_cursor):
    # https://docs.databricks.com/aws/en/sql/language-manual/sql-ref-syntax-qry-select-qualify
    rows = assert_matches_warehouse(
        db_tool,
        native_cursor,
        """
        SELECT city, quantity AS `top quantity` FROM VALUES
            ('A', 10), ('A', 15), ('B', 8), ('B', 4) AS dealer(city, quantity)
        QUALIFY ROW_NUMBER() OVER (PARTITION BY city ORDER BY quantity DESC) = 1
        ORDER BY city
        """,
    )
    assert rows == [["A", "15"], ["B", "8"]]


def test_unknown_column_preserves_warehouse_error(db_tool, native_cursor):
    from databricks.sql.exc import DatabaseError

    sql = "SELECT missing_quantity FROM VALUES (1) AS stock(quantity)"
    with pytest.raises(DatabaseError, match=r"\[UNRESOLVED_COLUMN\.WITH_SUGGESTION\]"):
        native_cursor.execute(sql)
    result = db_tool.execute_sql(sql)
    assert result.success == 0
    assert "[UNRESOLVED_COLUMN.WITH_SUGGESTION]" in result.error


def test_delta_merge_updates_inserts_and_preserves_unmatched_rows(db_tool, native_cursor, writable_namespace):
    # https://docs.databricks.com/aws/en/delta/merge
    table = f"{writable_namespace}.`stock`"
    for statement in (
        f"CREATE TABLE {table} (id INT, qty INT) USING DELTA",
        f"INSERT INTO {table} VALUES (1, 10), (2, 20)",
        f"""
        MERGE INTO {table} AS target
        USING (SELECT * FROM VALUES (1, 12), (3, 30) AS changes(id, qty)) AS source
        ON target.id = source.id
        WHEN MATCHED THEN UPDATE SET qty = source.qty
        WHEN NOT MATCHED THEN INSERT (id, qty) VALUES (source.id, source.qty)
        """,
    ):
        result = db_tool.execute_sql(statement)
        assert result.success == 1, result.error
    rows = assert_matches_warehouse(db_tool, native_cursor, f"SELECT id, qty FROM {table} ORDER BY id")
    assert rows == [["1", "12"], ["2", "20"], ["3", "30"]]
