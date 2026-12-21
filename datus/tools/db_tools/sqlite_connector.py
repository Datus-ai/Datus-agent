# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import math
import sqlite3
import threading
import time
from collections.abc import Callable
from functools import wraps
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, override
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from datus_db_core import BaseSqlConnector, DatusDbException
from pandas import DataFrame
from pyarrow import Table

from datus.schemas.base import TABLE_TYPE
from datus.schemas.node_models import ExecuteSQLResult
from datus.tools.db_tools._migration_compat import MigrationTargetMixin
from datus.tools.db_tools.config import SQLiteConfig
from datus.utils.constants import DBType
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import get_logger

logger = get_logger(__name__)


def _serialized_connection(method: Callable[..., Any]) -> Callable[..., Any]:
    """Keep connection creation, cursor use, and closing in one critical section."""

    @wraps(method)
    def locked(self: "SQLiteConnector", *args: Any, **kwargs: Any) -> Any:
        with self._connection_lock:
            return method(self, *args, **kwargs)

    return locked


def _read_only_sqlite_uri(db_path: str) -> str:
    if not db_path.startswith("file:"):
        return f"{Path(db_path).resolve().as_uri()}?mode=ro"

    parts = urlsplit(db_path)
    query: list[tuple[str, str]] = []
    mode_seen = False
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if key.lower() == "mode":
            if not mode_seen:
                query.append((key, "ro"))
                mode_seen = True
            continue
        query.append((key, value))
    if not mode_seen:
        query.append(("mode", "ro"))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


class SQLiteConnector(BaseSqlConnector, MigrationTargetMixin):
    """
    Connector for SQLite databases using native sqlite3 SDK.
    """

    supports_query_timeout_override = find_spec("datus_db_core.query_timeout") is not None
    supports_read_query_timeout = True

    def __init__(self, config: SQLiteConfig):
        super().__init__(config, dialect=DBType.SQLITE)
        self.db_path = config.db_path.replace("sqlite:///", "")
        self.read_only = config.read_only
        self.check_same_thread = config.check_same_thread
        self.connection: Optional[sqlite3.Connection] = None
        # CLI health checks, foreground queries, and background schema sync share
        # this connector. Nested metadata helpers also acquire the same lock.
        self._connection_lock = threading.RLock()

        # Set the context-independent default (``_default_database``), NOT the
        # ContextVar-backed ``database_name`` property. The connector is built
        # once and cached, often in a worker thread / async task (startup schema
        # init, ``_init_connection``'s ThreadPoolExecutor); a ``database_name``
        # setter would only populate the *building* context's ContextVar, so any
        # later read from another context falls back to an empty default. Writing
        # ``_default_database`` makes the name visible from every context while
        # still allowing per-operation overrides via ``switch_context``.
        if config.database_name:
            self._default_database = config.database_name
        else:
            from datus.configuration.agent_config import file_stem_from_uri

            self._default_database = file_stem_from_uri(self.db_path)

    @override
    @_serialized_connection
    def connect(self):
        """Establish connection to SQLite database."""
        if self.connection:
            return

        try:
            connect_path = self.db_path
            connect_kwargs: Dict[str, Any] = {
                "timeout": self.timeout_seconds,
                "check_same_thread": self.check_same_thread,
            }
            if self.read_only and self.db_path != ":memory:":
                connect_path = _read_only_sqlite_uri(self.db_path)
                connect_kwargs["uri"] = True
            self.connection = sqlite3.connect(  # noqa: TID251
                connect_path,
                **connect_kwargs,
            )
            self.connection.row_factory = sqlite3.Row
        except Exception as e:
            raise DatusException(
                ErrorCode.DB_CONNECTION_FAILED,
                message_args={"error_message": str(e)},
            ) from e

    @override
    @_serialized_connection
    def close(self):
        """Close the database connection."""
        if self.connection:
            try:
                self.connection.close()
            except Exception as e:
                logger.warning(f"Error closing SQLite connection: {e}")
            finally:
                self.connection = None

    @override
    @_serialized_connection
    def test_connection(self) -> bool:
        """Test the database connection."""
        opened_here = self.connection is None
        try:
            self.connect()
            cursor = self.connection.cursor()
            cursor.execute("SELECT 1")
            cursor.fetchone()
            return True
        except Exception as e:
            raise DatusException(
                ErrorCode.DB_CONNECTION_FAILED,
                message_args={"error_message": str(e)},
            ) from e
        finally:
            if opened_here:
                self.close()

    def _handle_exception(self, e: Exception, sql: str = "") -> DatusException:
        """Handle SQLite exceptions and map to appropriate Datus ErrorCode."""
        if isinstance(e, DatusException):
            return e

        error_msg = str(e).lower()

        if isinstance(e, sqlite3.OperationalError):
            if "syntax error" in error_msg or "near" in error_msg:
                return DatusException(
                    ErrorCode.DB_EXECUTION_SYNTAX_ERROR,
                    message_args={"sql": sql, "error_message": str(e)},
                )
            elif "no such table" in error_msg:
                return DatusException(
                    ErrorCode.DB_TABLE_NOT_EXISTS,
                    message_args={"table_name": sql, "error_message": str(e)},
                )
            elif "locked" in error_msg or "database is locked" in error_msg:
                return DatusException(
                    ErrorCode.DB_CONNECTION_TIMEOUT,
                    message_args={"error_message": str(e)},
                )
            else:
                return DatusException(
                    ErrorCode.DB_EXECUTION_ERROR,
                    message_args={"sql": sql, "error_message": str(e)},
                )
        elif isinstance(e, sqlite3.IntegrityError):
            return DatusException(
                ErrorCode.DB_CONSTRAINT_VIOLATION,
                message_args={"sql": sql, "error_message": str(e)},
            )
        elif isinstance(e, sqlite3.ProgrammingError):
            return DatusException(
                ErrorCode.DB_EXECUTION_SYNTAX_ERROR,
                message_args={"sql": sql, "error_message": str(e)},
            )
        else:
            return DatusException(
                ErrorCode.DB_EXECUTION_ERROR,
                message_args={"sql": sql, "error_message": str(e)},
            )

    @override
    @_serialized_connection
    def execute_insert(self, sql: str) -> ExecuteSQLResult:
        """Execute an INSERT SQL statement."""
        try:
            self.connect()
            cursor = self.connection.cursor()
            cursor.execute(sql)
            self.connection.commit()
            return ExecuteSQLResult(
                success=True,
                sql_query=sql,
                sql_return=str(cursor.lastrowid),
                row_count=cursor.rowcount,
            )
        except Exception as e:
            ex = self._handle_exception(e, sql)
            return ExecuteSQLResult(
                success=False,
                error=str(ex),
                sql_query=sql,
            )

    @override
    @_serialized_connection
    def execute_update(self, sql: str) -> ExecuteSQLResult:
        """Execute an UPDATE SQL statement."""
        try:
            self.connect()
            cursor = self.connection.cursor()
            cursor.execute(sql)
            self.connection.commit()
            return ExecuteSQLResult(
                success=True,
                sql_query=sql,
                sql_return=str(cursor.rowcount),
                row_count=cursor.rowcount,
            )
        except Exception as e:
            ex = self._handle_exception(e, sql)
            return ExecuteSQLResult(
                success=False,
                error=str(ex),
                sql_query=sql,
            )

    @override
    @_serialized_connection
    def execute_delete(self, sql: str) -> ExecuteSQLResult:
        """Execute a DELETE SQL statement."""
        try:
            self.connect()
            cursor = self.connection.cursor()
            cursor.execute(sql)
            self.connection.commit()
            return ExecuteSQLResult(
                success=True,
                sql_query=sql,
                sql_return=str(cursor.rowcount),
                row_count=cursor.rowcount,
            )
        except Exception as e:
            ex = self._handle_exception(e, sql)
            return ExecuteSQLResult(
                success=False,
                error=str(ex),
                sql_query=sql,
            )

    @override
    @_serialized_connection
    def execute_ddl(self, sql: str) -> ExecuteSQLResult:
        """Execute a DDL SQL statement."""
        try:
            self.connect()
            cursor = self.connection.cursor()
            cursor.execute(sql)
            self.connection.commit()
            return ExecuteSQLResult(
                success=True,
                sql_query=sql,
                sql_return="Success",
                row_count=0,
            )
        except Exception as e:
            ex = self._handle_exception(e, sql)
            return ExecuteSQLResult(
                success=False,
                error=str(ex),
                sql_query=sql,
            )

    @override
    def execute_query(
        self,
        sql: str,
        result_format: Literal["csv", "arrow", "pandas", "list"] = "csv",
        *,
        query_timeout_seconds: int | None = None,
        query_deadline_monotonic: Optional[float] = None,
    ) -> ExecuteSQLResult:
        """Execute a SELECT query."""

        def timeout_result(error: str = "Query deadline expired before SQL execution.") -> ExecuteSQLResult:
            return ExecuteSQLResult(
                success=False, error=error, error_code=ErrorCode.DB_EXECUTION_TIMEOUT.code, sql_query=sql
            )

        cursor = None
        acquired = False
        deadline = query_deadline_monotonic
        interrupted = False
        handler_installed = False
        original_busy_timeout = None

        def progress() -> int:
            nonlocal interrupted
            interrupted = time.monotonic() >= deadline
            return int(interrupted)

        try:
            if query_timeout_seconds is not None:
                from datus.utils.sql_utils import is_single_select_statement

                if type(query_timeout_seconds) is not int or query_timeout_seconds <= 0:
                    raise ValueError("query_timeout_seconds must be a positive integer")
                if not is_single_select_statement(sql, self.dialect):
                    raise ValueError("A per-query timeout can only be set on a single SELECT query")
                if deadline is None:
                    deadline = time.monotonic() + query_timeout_seconds

            if deadline is None:
                acquired = self._connection_lock.acquire()
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return timeout_result()
                acquired = self._connection_lock.acquire(timeout=max(0.0, remaining))
                if not acquired or deadline <= time.monotonic():
                    return timeout_result()

            self.connect()
            cursor = self.connection.cursor()
            if deadline is not None:
                busy_timeout = cursor.execute("PRAGMA busy_timeout").fetchone()[0]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return timeout_result()
                budget_ms = math.ceil(remaining * 1000)
                if budget_ms < busy_timeout:
                    original_busy_timeout = busy_timeout
                    cursor.execute(f"PRAGMA busy_timeout = {budget_ms}")
                self.connection.set_progress_handler(progress, 1000)
                handler_installed = True

            cursor.execute(sql)
            rows = cursor.fetchall()
            if deadline is not None and time.monotonic() >= deadline:
                return timeout_result("Query deadline expired after fetching rows.")
            columns = [desc[0] for desc in cursor.description] if cursor.description else []

            # Convert to list of dicts
            result_list = [dict(zip(columns, row)) for row in rows]
            row_count = len(rows)

            if result_format in {"csv", "arrow", "pandas"}:
                # Keep the cursor's projection even when there are no rows.
                df = DataFrame(result_list, columns=columns)
                if result_format == "csv":
                    result = df.to_csv(index=False)
                elif result_format == "arrow":
                    result = Table.from_pandas(df)
                else:  # pandas
                    result = df
            else:  # list
                result = result_list

            return ExecuteSQLResult(
                success=True,
                sql_query=sql,
                sql_return=result,
                row_count=row_count,
                result_format=result_format,
                column_names=columns if not rows else None,
            )
        except sqlite3.OperationalError as exc:
            sqlite_code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
            if sqlite_code == sqlite3.SQLITE_INTERRUPT and interrupted:
                return timeout_result(str(exc))
            if (
                sqlite_code == sqlite3.SQLITE_BUSY
                and original_busy_timeout is not None
                and time.monotonic() >= deadline
            ):
                return timeout_result(str(exc))
            return ExecuteSQLResult(success=False, error=str(self._handle_exception(exc, sql)), sql_query=sql)
        except DatusDbException as exc:
            return ExecuteSQLResult(success=False, error=str(exc), sql_query=sql)
        except Exception as e:
            ex = self._handle_exception(e, sql)
            return ExecuteSQLResult(
                success=False,
                error=str(ex),
                sql_query=sql,
            )
        finally:
            try:
                if handler_installed:
                    self.connection.set_progress_handler(None, 0)
                if original_busy_timeout is not None:
                    cursor.execute(f"PRAGMA busy_timeout = {original_busy_timeout}")
            finally:
                try:
                    if cursor is not None:
                        cursor.close()
                finally:
                    if acquired:
                        self._connection_lock.release()

    @override
    def execute_pandas(self, sql: str) -> ExecuteSQLResult:
        """Execute query and return pandas DataFrame."""
        return self.execute_query(sql, result_format="pandas")

    @override
    def execute_csv(self, sql: str) -> ExecuteSQLResult:
        """Execute query and return CSV format."""
        return self.execute_query(sql, result_format="csv")

    @override
    @_serialized_connection
    def execute_queries(self, queries: List[str]) -> List[Any]:
        """Execute multiple queries."""
        results = []
        self.connect()
        try:
            for query in queries:
                cursor = self.connection.cursor()
                cursor.execute(query)
                if cursor.description:
                    rows = cursor.fetchall()
                    columns = [desc[0] for desc in cursor.description]
                    results.append([dict(zip(columns, row)) for row in rows])
                else:
                    results.append(cursor.rowcount)
            self.connection.commit()
        except Exception as e:
            self.connection.rollback()
            raise self._handle_exception(e, "\n".join(queries))
        return results

    @override
    def execute_content_set(self, sql_query: str) -> ExecuteSQLResult:
        """Execute SET/USE commands (SQLite doesn't support these)."""
        return ExecuteSQLResult(
            success=True,
            sql_query=sql_query,
            sql_return="SQLite does not support context switching",
            row_count=0,
        )

    @override
    @_serialized_connection
    def get_tables(self, catalog_name: str = "", database_name: str = "", schema_name: str = "") -> List[str]:
        """Get all table names."""
        self.connect()
        cursor = self.connection.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
        return [row[0] for row in cursor.fetchall()]

    @override
    @_serialized_connection
    def get_views(self, catalog_name: str = "", database_name: str = "", schema_name: str = "") -> List[str]:
        """Get all view names."""
        self.connect()
        cursor = self.connection.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='view'")
        return [row[0] for row in cursor.fetchall()]

    @override
    def full_name(
        self, catalog_name: str = "", database_name: str = "", schema_name: str = "", table_name: str = ""
    ) -> str:
        return f'"{table_name}"'

    @override
    def do_switch_context(self, catalog_name: str = "", database_name: str = "", schema_name: str = ""):
        """SQLite does not support switch context"""

    @_serialized_connection
    def _get_schema_with_ddl(
        self, database_name: str = "", table_type: str = "table", filter_tables: Optional[List[str]] = None
    ) -> List[Dict[str, str]]:
        """Get schema with DDL for tables or views."""
        self.connect()
        cursor = self.connection.cursor()
        cursor.execute(f"SELECT name, sql FROM sqlite_master WHERE type='{table_type}'")

        schema_list = []
        for row in cursor.fetchall():
            table_name = row[0]
            definition = row[1]

            # Skip SQLite system tables
            if table_name.startswith("sqlite_"):
                continue

            if filter_tables and table_name not in filter_tables:
                continue

            schema_list.append(
                {
                    "identifier": self.identifier(
                        database_name=database_name,
                        table_name=table_name,
                    ),
                    "catalog_name": "",
                    "database_name": database_name,
                    "schema_name": "",
                    "table_name": table_name,
                    "definition": definition,
                    "table_type": table_type,
                }
            )

        return schema_list

    @override
    def get_tables_with_ddl(
        self, catalog_name: str = "", database_name: str = "", schema_name: str = "", tables: Optional[List[str]] = None
    ) -> List[Dict[str, str]]:
        """Get tables with DDL definitions."""
        return self._get_schema_with_ddl(
            database_name=database_name or self.database_name,
            table_type="table",
            filter_tables=tables,
        )

    @override
    def get_views_with_ddl(
        self, catalog_name: str = "", database_name: str = "", schema_name: str = ""
    ) -> List[Dict[str, str]]:
        """Get views with DDL definitions."""
        return self._get_schema_with_ddl(
            database_name=database_name or self.database_name,
            table_type="view",
        )

    @override
    @_serialized_connection
    def get_schema(
        self, catalog_name: str = "", database_name: str = "", schema_name: str = "", table_name: str = ""
    ) -> List[Dict[str, str]]:
        """Get schema information for a table."""
        if not table_name:
            return []

        self.connect()
        cursor = self.connection.cursor()
        try:
            cursor.execute(f'PRAGMA table_info("{table_name}")')
            columns = cursor.fetchall()
            return [
                {
                    "cid": col[0],
                    "name": col[1],
                    "type": col[2],
                    "nullable": not bool(col[3]),  # Normalize: invert notnull to nullable
                    "default_value": col[4],  # Normalize: dflt_value to default_value
                    "pk": col[5],
                }
                for col in columns
            ]
        except Exception as e:
            raise self._handle_exception(e, f'PRAGMA table_info("{table_name}")')

    @override
    @_serialized_connection
    def get_sample_rows(
        self,
        tables: Optional[List[str]] = None,
        top_n: int = 5,
        catalog_name: str = "",
        database_name: str = "",
        schema_name: str = "",
        table_type: TABLE_TYPE = "table",
    ) -> List[Dict[str, Any]]:
        """Get sample rows from tables."""
        self.connect()
        samples = []

        if tables:
            for table_name in tables:
                try:
                    cursor = self.connection.cursor()
                    cursor.execute(f'SELECT * FROM "{table_name}" LIMIT {top_n}')
                    rows = cursor.fetchall()
                    if rows:
                        columns = [desc[0] for desc in cursor.description]
                        df = DataFrame([dict(zip(columns, row)) for row in rows])
                        samples.append(
                            {
                                "catalog_name": "",
                                "database_name": database_name or self.database_name,
                                "schema_name": "",
                                "table_name": table_name,
                                "sample_rows": df.to_csv(index=False),
                            }
                        )
                except Exception as e:
                    logger.warning(f"Failed to get sample rows for table {table_name}: {e}")
        else:
            # Get all tables/views
            all_tables = []
            if table_type in ("full", "table"):
                all_tables.extend(self.get_tables())
            if table_type in ("full", "view"):
                all_tables.extend(self.get_views())

            for table_name in all_tables:
                try:
                    cursor = self.connection.cursor()
                    cursor.execute(f'SELECT * FROM "{table_name}" LIMIT {top_n}')
                    rows = cursor.fetchall()
                    if rows:
                        columns = [desc[0] for desc in cursor.description]
                        df = DataFrame([dict(zip(columns, row)) for row in rows])
                        samples.append(
                            {
                                "catalog_name": "",
                                "database_name": database_name or self.database_name,
                                "schema_name": "",
                                "table_name": table_name,
                                "sample_rows": df.to_csv(index=False),
                            }
                        )
                except Exception as e:
                    logger.warning(f"Failed to get sample rows for table {table_name}: {e}")

        return samples

    def to_dict(self) -> Dict[str, Any]:
        """Convert connector to serializable dictionary."""
        return {"db_type": DBType.SQLITE, "db_path": self.db_path}

    @override
    def get_databases(self, catalog_name: str = "", include_sys: bool = False) -> List[str]:
        """SQLite has only one database (the file itself)."""
        return ["main"]

    def get_type(self) -> str:
        return DBType.SQLITE

    # ==================== MigrationTargetMixin ====================

    def describe_migration_capabilities(self) -> Dict[str, Any]:
        return {
            "supported": True,
            "dialect_family": "sqlite",
            "requires": [],  # SQLite is single-file, no distribution/partition
            "forbids": [
                "DUPLICATE KEY (StarRocks-only)",
                "DISTRIBUTED BY HASH ... BUCKETS (StarRocks-only)",
                "ENGINE = ... (MySQL/ClickHouse syntax)",
            ],
            "type_hints": {
                "VARCHAR": "TEXT (SQLite uses type affinity; all strings -> TEXT)",
                "TEXT": "TEXT",
                "JSON": "TEXT (store JSON as text; use json_extract() to query)",
                "DECIMAL(p,s)": "NUMERIC",
                "DOUBLE": "REAL",
                "FLOAT": "REAL",
                "BOOLEAN": "INTEGER (SQLite stores bools as 0/1)",
                "DATE": "TEXT (ISO-8601 format)",
                "TIMESTAMP": "TEXT (ISO-8601 format)",
                "BLOB": "BLOB",
                "HUGEINT": "NUMERIC (SQLite INTEGER is max 64-bit)",
                "LARGEINT": "NUMERIC",
            },
            "example_ddl": (
                "CREATE TABLE t (\n  id INTEGER PRIMARY KEY,\n  name TEXT,\n  amount NUMERIC,\n  created_at TEXT\n)"
            ),
        }

    def suggest_table_layout(self, columns: List[Dict[str, Any]]) -> Dict[str, Any]:
        # SQLite is embedded single-file — no distribution hints.
        return {}

    def validate_ddl(self, ddl: str) -> List[str]:
        import re as _re

        errors: List[str] = []
        upper = ddl.upper()
        # Match across arbitrary whitespace (spaces, tabs, newlines) so irregular
        # formatting still trips the dialect checks — e.g. `ENGINE   =` and
        # `DISTRIBUTED\nBY` should both be caught.
        if _re.search(r"DUPLICATE\s+KEY", upper):
            errors.append("DUPLICATE KEY is StarRocks-only syntax; SQLite does not support it")
        if _re.search(r"DISTRIBUTED\s+BY", upper) and "BUCKETS" in upper:
            errors.append("DISTRIBUTED BY ... BUCKETS is StarRocks syntax; SQLite does not support it")
        if _re.search(r"\bENGINE\s*=", upper):
            errors.append("ENGINE clause is MySQL/ClickHouse syntax; SQLite does not support it")
        return errors

    def map_source_type(self, source_dialect: str, source_type: str) -> Optional[str]:
        """Map source types to SQLite's 5 affinity classes (TEXT/NUMERIC/INTEGER/REAL/BLOB).

        INTEGER and TEXT pass through unchanged (return None → LLM keeps them).
        """
        import re as _re

        base = _re.sub(r"\(.*\)", "", source_type.strip().upper()).strip()
        overrides = {
            # Strings → TEXT
            "VARCHAR": "TEXT",
            "CHAR": "TEXT",
            "STRING": "TEXT",
            "UUID": "TEXT",
            "JSON": "TEXT",
            "JSONB": "TEXT",
            "VARIANT": "TEXT",
            # Fixed-precision numbers → NUMERIC
            "DECIMAL": "NUMERIC",
            "NUMBER": "NUMERIC",
            "HUGEINT": "NUMERIC",
            "LARGEINT": "NUMERIC",
            # Floating point → REAL
            "DOUBLE": "REAL",
            "FLOAT": "REAL",
            "FLOAT4": "REAL",
            "FLOAT8": "REAL",
            # Boolean → INTEGER (0/1)
            "BOOLEAN": "INTEGER",
            "BOOL": "INTEGER",
            # Dates → TEXT (ISO-8601 by convention)
            "DATE": "TEXT",
            "TIMESTAMP": "TEXT",
            "TIMESTAMPTZ": "TEXT",
            "DATETIME": "TEXT",
            "TIME": "TEXT",
        }
        return overrides.get(base)
