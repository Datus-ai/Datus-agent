# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import asyncio
import functools
import json
import os
import random
import re
import threading
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from importlib.util import find_spec
from time import sleep as _sleep
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Set, TypeVar, override
from uuid import uuid4

import duckdb
from datus_db_core import BaseSqlConnector, DatusDbException, SchemaNamespaceMixin, list_to_in_str
from pydantic import BaseModel, Field

from datus.schemas.base import TABLE_TYPE
from datus.schemas.node_models import ExecuteSQLResult
from datus.tools.db_tools._migration_compat import MigrationTargetMixin
from datus.tools.db_tools.config import DuckDBConfig
from datus.utils.constants import DBType
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import get_logger

logger = get_logger(__name__)

# Request-local limits must never be stored on a shared connector.
DUCKDB_CANCEL: ContextVar[threading.Event | None] = ContextVar("duckdb_cancel", default=None)
DUCKDB_OPEN_DEADLINE: ContextVar[float | None] = ContextVar("duckdb_open_deadline", default=None)

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow as pa


@dataclass(frozen=True)
class DuckDBTransferResult:
    rows_written: int
    create_sql: str | None
    resolved_target: tuple[str, str, str]


class DuckDBTransferError(Exception):
    def __init__(self, stage: str, error: Exception):
        super().__init__(str(error))
        self.stage = stage
        self.error = error


def _quote_transfer_identifier(name: str) -> str:
    if not name or "\x00" in name:
        raise ValueError(f"Invalid DuckDB identifier: {name!r}")
    return '"' + name.replace('"', '""') + '"'


class _DBMetadataNames(BaseModel):
    """
    The corresponding database commands are SHOW/SHOW CREAT/INFORMATION_SCHEMA.<TABLES>
    """

    info_table: str = Field(..., init=True, description="The name of metadata table")
    name_field: str = Field(..., init=True, description="Fields corresponding to names in metadata table")
    has_sql_field: bool = Field(True, init=True, description="Is there a SQL field.")


METADATA_DICT: Dict[str, _DBMetadataNames] = {
    "database": _DBMetadataNames(info_table="duckdb_databases", name_field="database_name", has_sql_field=False),
    "schema": _DBMetadataNames(info_table="duckdb_schemas", name_field="schema_name", has_sql_field=True),
    "table": _DBMetadataNames(info_table="duckdb_tables", name_field="table_name", has_sql_field=True),
    "view": _DBMetadataNames(info_table="duckdb_views", name_field="view_name", has_sql_field=True),
}


def _metadata_names(_type: str) -> _DBMetadataNames:
    if _type not in METADATA_DICT:
        raise DatusException(ErrorCode.COMMON_FIELD_INVALID, f"Invalid type `{_type}` for Database table type")
    return METADATA_DICT[_type]


_F = TypeVar("_F", bound=Callable[..., Any])


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _serialised(method: _F) -> _F:
    """Serialise calls that touch ``self.connection`` against the connector's RLock.

    ``DuckDBPyConnection`` is not thread-safe — concurrent ``execute()``
    on the same instance races on the shared result/statement state and
    manifests as ``description=None``, empty rows, or DuckDB's NULL-
    shared_ptr INTERNAL Error (and in our local repro, a Python SIGSEGV).
    Dashboard's multi-chart fan-out hits this hard because every chart's
    filter query lands on the same cached connector via ``asyncio.to_thread``.

    Applied as a decorator (rather than ``with self._lock:`` inside each
    method body) so the lock change is one line per method instead of a
    full re-indent — the connector's body stays diffable and reviewable.
    """

    @functools.wraps(method)
    def wrapper(self: "DuckdbConnector", *args: Any, **kwargs: Any) -> Any:
        with self._operation():
            return method(self, *args, **kwargs)

    return wrapper  # type: ignore[return-value]


class DuckdbConnector(BaseSqlConnector, SchemaNamespaceMixin, MigrationTargetMixin):
    """
    Connector for DuckDB databases with schema support using native DuckDB SDK.
    """

    supports_query_timeout_override = find_spec("datus_db_core.query_timeout") is not None
    supports_read_query_timeout = True

    supports_streaming_read = True

    def iter_query_batches(self, sql: str, batch_size: int = 5000):
        """Yield Arrow tables while holding this connector's cursor lock."""
        import pyarrow as pa

        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        with self.exclusive_connection(for_write=self._requires_write(sql)) as connection:
            reader = connection.execute(sql).fetch_record_batch(rows_per_batch=batch_size)
            try:
                emitted = False
                for batch in reader:
                    emitted = True
                    yield pa.Table.from_batches([batch])
                if not emitted:
                    yield pa.Table.from_batches([], schema=reader.schema)
            finally:
                reader.close()

    def __init__(self, config: DuckDBConfig):
        super().__init__(config, dialect=DBType.DUCKDB)
        self.db_path = config.db_path.replace("duckdb:///", "")
        # ``RLock`` so same-thread re-entry (e.g. ``get_sample_rows`` →
        # ``get_tables_with_ddl`` → ``_get_meta_with_ddl``) doesn't deadlock.
        self._lock = threading.RLock()
        self.connection: Optional[duckdb.DuckDBPyConnection] = None
        self.enable_external_access = config.enable_external_access
        self.memory_limit = config.memory_limit
        self.read_only = config.read_only
        self.iceberg_config = config.iceberg or {}
        self._operation_depth = 0
        # In-memory data and attached Iceberg catalogs belong to the session.
        self._close_after_use = bool(
            config.close_after_use
            and self.db_path
            and not self.db_path.startswith(":memory:")
            and not self.iceberg_config
        )
        # Switching modes is safe only when the outer operation releases
        # its session. A permanently read-only binding must never be upgraded.
        self._read_only_queries = self._close_after_use and config.read_only_queries and not self.read_only
        self._default_schema = config.schema_name or ("" if self.iceberg_config else "main")
        self._bound_schema: ContextVar[str | None] = ContextVar("duckdb_bound_schema", default=None)

        # Set the context-independent default (``_default_database``), NOT the
        # ContextVar-backed ``database_name`` property. The connector is cached
        # and frequently built in a worker thread / async task, so a
        # ``database_name`` setter would only populate that context's ContextVar
        # and later cross-context reads would fall back to an empty default. See
        # ``SQLiteConnector.__init__`` for the full rationale.
        if config.initial_database or config.database_name:
            self._default_database = config.initial_database or config.database_name
        elif self.db_path == ":memory:":
            # In-memory DuckDB has no file stem, and DuckDB names the database
            # ``memory`` (not ``:memory:``). Leave the default empty so metadata
            # listing falls back to enumerating every attached database — the
            # ``memory`` db plus any ATTACHed iceberg REST catalog (e.g. ``lake``).
            self._default_database = ""
        else:
            from datus.configuration.agent_config import file_stem_from_uri

            self._default_database = file_stem_from_uri(self.db_path)

    def _acquire_operation(self, timeout: float = -1) -> bool:
        if not self._lock.acquire(timeout=timeout):
            return False
        self._operation_depth += 1
        return True

    def _release_operation(self) -> None:
        try:
            self._operation_depth -= 1
            if self._close_after_use and not self._operation_depth:
                self.close()
        finally:
            self._lock.release()

    @contextmanager
    def _operation(self):
        """Keep nested metadata calls and explicit multi-statement work on one session."""
        self._acquire_operation()
        try:
            yield
        finally:
            self._release_operation()

    def _requires_write(self, sql: str) -> bool:
        if not self._read_only_queries:
            return False
        from datus.utils.sql_utils import validate_read_only_sql

        # Generic query APIs can also receive DML with RETURNING or scripts.
        # Choose the mode before dispatch. Never replay failed SQL as a writer.
        violation, _ = validate_read_only_sql(sql, self.dialect)
        return violation is not None

    @override
    def connect(self, *, deadline: float | None = None, for_write: bool = False):
        """Open the session. With close_after_use a standalone call only validates the binding."""
        if self.connection is not None:
            return
        with self._operation():
            if self.connection is None:
                read_only = self.read_only or (self._read_only_queries and not for_write)
                # DBManager probes before the first operation. Preserve creation
                # of a new writable database, but never create one on a read.
                if self._read_only_queries and self._operation_depth == 1 and not os.path.exists(self.db_path):
                    read_only = False
                self._connect_locked(deadline=deadline, read_only=read_only)

    def _open_file(self, *, deadline: float | None, **options: Any) -> duckdb.DuckDBPyConnection:
        """Retry only an unambiguous lock failure before a native session exists."""
        delays = iter((0.1, 0.2, 0.4, 0.8) if self._close_after_use else ())
        cancelled = DUCKDB_CANCEL.get() if self._close_after_use else None
        if self._close_after_use and deadline is None:
            deadline = DUCKDB_OPEN_DEADLINE.get()
        while True:
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError("SQL execution was cancelled")
            if deadline is not None and time.monotonic() >= deadline:
                raise DatusException(ErrorCode.DB_EXECUTION_TIMEOUT, message="DuckDB open deadline expired.")
            try:
                return duckdb.connect(self.db_path, **options)
            except duckdb.IOException as exc:
                detail = str(exc)
                if not (
                    detail.startswith("IO Error: Could not set lock on file ") and "Conflicting lock is held" in detail
                ):
                    raise
                delay = next(delays, None)
                # An eager probe on the event loop must never block other requests.
                if delay is None or _on_event_loop():
                    raise DatusException(ErrorCode.DB_FILE_LOCKED) from exc
                wait = random.uniform(delay / 2, delay)
                if deadline is not None and time.monotonic() + wait >= deadline:
                    raise DatusException(
                        ErrorCode.DB_EXECUTION_TIMEOUT, message="DuckDB file lock wait exceeds query deadline."
                    ) from exc
                if cancelled is None:
                    _sleep(wait)
                else:
                    cancelled.wait(wait)

    def _bind_schema(self, schema: str) -> None:
        identifier = '"' + schema.replace('"', '""') + '"'
        self.connection.execute(f"SET schema={self._sql_literal(identifier)}")

    def _connect_locked(self, *, deadline: float | None, read_only: bool) -> None:
        if self.config.iceberg is not None and not self.enable_external_access:
            raise DatusException(
                ErrorCode.DB_CONNECTION_FAILED,
                message_args={
                    "error_message": "DuckDB Iceberg requires enable_external_access: true on the datasource."
                },
            )

        try:
            # Align with the `custom_user_agent` that duckdb_engine auto-injects on every connect:
            # without this, any same-process SQLAlchemy+duckdb_engine client hits
            # DuckDB's config-consistency check and fails with
            # "Can't open a connection to same database file with a different configuration".
            try:
                import sqlalchemy as _sa
                from duckdb_engine import __version__ as _de_ver
            except ImportError:
                options = {}
            else:
                options = {"config": {"custom_user_agent": f"duckdb_engine/{_de_ver}(sqlalchemy/{_sa.__version__})"}}
            self.connection = self._open_file(deadline=deadline, read_only=read_only, **options)

            # Per-session settings — kept as post-connect SET so they don't enter
            # DuckDB's instance-config equality check.
            #
            # ``extension_directory`` must be SET explicitly: DuckDB has no env-var
            # equivalent (verified — it silently falls back to ``$HOME/.duckdb``),
            # and a container's build user and runtime user need not share a HOME.
            # Deployments that bake extensions into the image (see the Dockerfile's
            # ``excel`` layer) point this at that directory so an egress-less pod
            # can still ``LOAD`` them.
            extension_dir = os.environ.get("DATUS_DUCKDB_EXTENSION_DIRECTORY", "").strip()
            if extension_dir:
                self.connection.execute(f"SET extension_directory={self._sql_literal(extension_dir)}")

            if self.memory_limit:
                self.connection.execute(f"SET memory_limit='{self.memory_limit}'")

            if not self.enable_external_access:
                self.connection.execute("SET enable_external_access=false")

            if self.iceberg_config:
                self._setup_iceberg()

            if self.config.initial_database:
                database_identifier = '"' + self.config.initial_database.replace('"', '""') + '"'
                self.connection.execute(f"USE {database_identifier}")

            # Bind the native session before the registry publishes this
            # connector. ContextVars alone cannot change unqualified SQL reads.
            schema = self.schema_name if self._close_after_use else self.config.schema_name
            if schema:
                try:
                    self._bind_schema(schema)
                except duckdb.CatalogException:
                    # A writer may have dropped a previously selected schema between
                    # opens. Never mask an invalid new or configured binding.
                    if (
                        not self._close_after_use
                        or schema == self._default_schema
                        or schema != self._bound_schema.get()
                    ):
                        raise
                    self._bind_schema(self._default_schema)
                    self.schema_name = self._default_schema
                if self._close_after_use:
                    self._bound_schema.set(self.schema_name)

        except Exception as e:
            if self.connection is not None:
                self.connection.close()
                self.connection = None
            if isinstance(e, DatusException) and e.code in (ErrorCode.DB_FILE_LOCKED, ErrorCode.DB_EXECUTION_TIMEOUT):
                raise
            detail = str(e)
            raise DatusException(
                ErrorCode.DB_CONNECTION_FAILED,
                message_args={"error_message": detail},
            ) from e

    def guarded_read_scope(self):
        """Keep the file open from the plan check through the enforced read."""
        return self._operation() if self._close_after_use else nullcontext()

    @contextmanager
    def exclusive_connection(self, *, for_write: bool = True):
        """Yield the raw ``DuckDBPyConnection`` while holding the connector's lock.

        For multi-statement units that need cursor metadata (``description``)
        rather than an :class:`ExecuteSQLResult` — building a set of VIEWs over a
        spreadsheet, say. Two reasons it goes through here instead of reaching
        for ``.connection`` directly:

        * ``DuckDBPyConnection`` is not thread-safe (see :func:`_serialised`), and
          a multi-statement unit must hold the lock across *all* of it, not
          per call.
        * Opening a second ``duckdb.connect()`` on the same file would trip
          DuckDB's instance-config equality check ("Can't open a connection to
          same database file with a different configuration"), so callers must
          share this connector's single connection.
        """
        # Lock first, then connect inside it. ``connect()`` takes the same
        # RLock re-entrantly, and holding it across both steps is what stops a
        # concurrent ``close()`` from landing between them and handing the caller
        # a ``None`` connection.
        with self._operation():
            self.connect(for_write=for_write)
            yield self.connection

    @staticmethod
    def _resolve_transfer_target(
        cursor: duckdb.DuckDBPyConnection, parts: list[str]
    ) -> tuple[tuple[str, str, str], bool, bool] | None:
        """Bind the target and return its physical name, existence and read-only status."""
        databases = {
            name.lower(): (engine == "duckdb" and not internal, readonly)
            for name, engine, internal, readonly in cursor.execute(
                "SELECT database_name, type, internal, readonly FROM system.main.duckdb_databases()"
            ).fetchall()
        }
        if len(parts) == 3 and parts[0].lower() in databases and not databases[parts[0].lower()][0]:
            return None

        target = ".".join(map(_quote_transfer_identifier, parts))
        plan_sql = "SELECT system.main.json_serialize_plan(?)"
        # The logical plan exposes the exact bound table without executing TRUNCATE.
        plan = json.loads(cursor.execute(plan_sql, [f"TRUNCATE TABLE {target}"]).fetchone()[0])
        exists = not plan["error"]
        if exists:
            info = plan["plans"][0]["table_info"]
        else:
            if plan.get("error_subtype") == "MISSING_ENTRY":
                # Bind CREATE separately: DuckDB may use a different namespace for creation.
                plan = json.loads(cursor.execute(plan_sql, [f"CREATE TABLE {target} (id INTEGER)"]).fetchone()[0])
            if plan["error"]:
                hint = " Use catalog.schema.table." if len(parts) == 2 else ""
                raise ValueError(f"Cannot resolve DuckDB transfer target {target}: {plan['error_message']}.{hint}")
            info = plan["plans"][0]["info"]

        resolved_target = (info["catalog"], info["schema"], info["table"])
        native, readonly = databases[resolved_target[0].lower()]
        return (resolved_target, exists, readonly) if native else None

    @staticmethod
    def _transfer_registration_data(
        data: "pa.Table | pd.DataFrame", text_columns: set[str]
    ) -> "pa.Table | pd.DataFrame":
        import numpy as np
        import pandas as pd
        import pyarrow as pa

        # The existing inference maps binary and nested values to VARCHAR.
        # Keep their Python text representation for those destinations.
        if isinstance(data, pa.Table):
            for index, name in enumerate(data.column_names):
                column = data.column(index)
                if name.lower() in text_columns and (
                    pa.types.is_nested(column.type)
                    or pa.types.is_binary(column.type)
                    or pa.types.is_large_binary(column.type)
                    or pa.types.is_fixed_size_binary(column.type)
                ):
                    values = column.to_pandas()
                    data = data.set_column(
                        index,
                        name,
                        pa.array([None if value is None else str(value) for value in values], type=pa.string()),
                    )
            return data

        frame = data.copy(deep=False)
        frame.columns = frame.columns.map(str)
        for name in frame.columns:
            if name.lower() in text_columns and frame[name].dtype == object:
                frame[name] = pd.Series(
                    [
                        str(value)
                        if isinstance(value, (bytes, bytearray, memoryview, dict, list, tuple, np.ndarray))
                        else value
                        for value in frame[name]
                    ],
                    index=frame.index,
                    dtype=object,
                )
        return frame

    def write_transfer_table(
        self,
        target_table: str,
        data: "pa.Table | pd.DataFrame",
        mode: Literal["replace", "append"],
        build_create_sql: Callable[[str, "pd.DataFrame"], str],
        before_write: Callable[[str], None],
    ) -> DuckDBTransferResult | None:
        """Write a native target atomically. Return None for targets handled by the legacy writer."""
        import pyarrow as pa

        stage = "target_prepare"
        cursor = None
        transaction = False
        registered_view = None
        try:
            with self.exclusive_connection() as conn:
                try:
                    parts = target_table.split(".")
                    if len(parts) > 3 or not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", part) for part in parts):
                        raise ValueError(f"Invalid DuckDB transfer target: {target_table!r}")
                    if mode not in ("replace", "append"):
                        raise ValueError(f"Invalid DuckDB transfer mode: {mode!r}")
                    # The independent cursor cannot see the parent session's temporary tables.
                    if tuple(part.lower() for part in parts[:-1]) in ((), ("main",), ("temp",), ("temp", "main")):
                        if conn.execute(
                            "SELECT 1 FROM system.information_schema.tables "
                            "WHERE table_catalog = 'temp' AND lower(table_name) = lower(?)",
                            [parts[-1]],
                        ).fetchone():
                            raise ValueError(f"Cannot transfer to session-local temporary table {target_table!r}.")

                    search_path = conn.execute("SELECT current_setting('search_path')").fetchone()[0]
                    cursor = conn.cursor()
                    cursor.execute(f"SET search_path={self._sql_literal(search_path)}")
                    cursor.execute("BEGIN TRANSACTION")
                    transaction = True
                    target = self._resolve_transfer_target(cursor, parts)
                    if target is None:
                        return None
                    resolved_target, exists, readonly = target
                    quoted_target = ".".join(map(_quote_transfer_identifier, resolved_target))
                    if readonly:
                        raise DatusException(
                            ErrorCode.DB_PERMISSION_DENIED,
                            message_args={
                                "operation": "transfer",
                                "error_message": f"Target {quoted_target} is read-only.",
                            },
                        )
                    if not exists and mode == "append":
                        raise DatusException(ErrorCode.DB_TABLE_NOT_EXISTS, message_args={"table_name": quoted_target})

                    before_write(quoted_target)
                    create_sql = None
                    arrow = isinstance(data, pa.Table)
                    if not exists:
                        create_sql = build_create_sql(
                            quoted_target, data.to_pandas(integer_object_nulls=True) if arrow else data
                        )
                        cursor.execute(create_sql)
                    elif mode == "replace":
                        cursor.execute(f"TRUNCATE TABLE {quoted_target}")

                    rows_written = 0
                    if len(data):
                        stage = "target_write"
                        names = data.column_names if arrow else list(map(str, data.columns))
                        if len({name.lower() for name in names}) != len(names):
                            raise ValueError("Transfer requires unique source column names.")
                        columns = ", ".join(map(_quote_transfer_identifier, names))
                        text_columns = {
                            name.lower()
                            for name, sql_type, *_ in cursor.execute(f"DESCRIBE {quoted_target}").fetchall()
                            if sql_type == "VARCHAR"
                        }
                        registered_view = f"_datus_transfer_{uuid4().hex}"
                        temp_view = f'"temp"."main".{_quote_transfer_identifier(registered_view)}'
                        cursor.register(registered_view, self._transfer_registration_data(data, text_columns))
                        rows_written = cursor.execute(
                            f"INSERT INTO {quoted_target} ({columns}) SELECT {columns} FROM {temp_view}"
                        ).fetchone()[0]
                        cursor.unregister(registered_view)
                        registered_view = None

                    stage = "commit"
                    cursor.execute("COMMIT")
                    transaction = False
                    return DuckDBTransferResult(rows_written, create_sql, resolved_target)
                finally:
                    if transaction:
                        try:
                            cursor.execute("ROLLBACK")
                        except Exception:
                            logger.warning("Could not roll back the DuckDB transfer transaction", exc_info=True)
                    if cursor is not None:
                        try:
                            if registered_view is not None:
                                cursor.unregister(registered_view)
                        except Exception:
                            logger.warning("Could not unregister the DuckDB transfer input", exc_info=True)
                        finally:
                            try:
                                cursor.close()
                            except Exception:
                                logger.warning("Could not close the DuckDB transfer cursor", exc_info=True)
        except DuckDBTransferError:
            raise
        except Exception as exc:
            if stage == "commit" and not isinstance(exc, DatusException):
                error = DatusException(ErrorCode.DB_TRANSACTION_FAILED, message_args={"error_message": str(exc)})
            else:
                error = self._handle_exception(exc) if isinstance(exc, duckdb.Error) else exc
            raise DuckDBTransferError(stage, error) from exc

    @staticmethod
    def _sql_literal(value: Any) -> str:
        return "'" + str(value).replace("'", "''") + "'"

    @staticmethod
    def _safe_identifier(value: Any, field_name: str) -> str:
        text = str(value)
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", text):
            raise DatusException(
                ErrorCode.COMMON_FIELD_INVALID,
                message_args={
                    "field_name": field_name,
                    "except_values": "SQL identifier matching [A-Za-z_][A-Za-z0-9_]*",
                    "your_value": text,
                },
            )
        return text

    @staticmethod
    def _bool_value(value: Any, default: bool = False) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on"}

    @classmethod
    def _s3_use_ssl(cls, cfg: Dict[str, Any], endpoint: Any) -> bool:
        configured = cfg.get("s3_use_ssl")
        if configured is not None and configured != "":
            return cls._bool_value(configured)
        if not endpoint:
            return True
        endpoint_text = str(endpoint).strip().lower()
        return endpoint_text.startswith("https://")

    def _load_extension(self, name: str) -> None:
        try:
            self.connection.execute(f"LOAD {name}")
        except Exception as load_error:
            try:
                self.connection.execute(f"INSTALL {name}")
                self.connection.execute(f"LOAD {name}")
            except Exception as retry_error:
                raise RuntimeError(
                    f"Failed to load DuckDB extension {name}; "
                    f"initial LOAD error: {load_error}; INSTALL/LOAD retry error: {retry_error}"
                ) from retry_error

    @classmethod
    def _sql_option(cls, name: str, value: Any) -> Optional[str]:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            return f"{name} " + ("true" if value else "false")
        return f"{name} {cls._sql_literal(value)}"

    @staticmethod
    def _rewrite_iceberg_create_or_replace_table(sql: str) -> Optional[str]:
        quoted_identifier = r'"(?:[^"]|"")+"'
        identifier = rf"(?:[A-Za-z_][A-Za-z0-9_]*|{quoted_identifier})"
        match = re.match(
            r"^\s*CREATE\s+OR\s+REPLACE\s+TABLE\s+"
            rf"({identifier}(?:\s*\.\s*{identifier})*)\s+(.*)\Z",
            sql,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if not match:
            return None
        table_name = match.group(1)
        remainder = match.group(2)
        return f"DROP TABLE IF EXISTS {table_name};\nCREATE TABLE {table_name} {remainder}"

    def _create_iceberg_secret_if_needed(self, cfg: Dict[str, Any]) -> Optional[str]:
        """Create a DuckDB Iceberg catalog secret when auth credentials are supplied."""
        if not self.connection:
            return None

        secret_name = cfg.get("iceberg_secret_name") or cfg.get("catalog_secret_name") or cfg.get("secret_name")
        create_secret = self._bool_value(cfg.get("create_iceberg_secret"), default=True)
        credential_keys = {
            "client_id",
            "client_secret",
            "oauth2_server_uri",
            "oauth2_scope",
            "oauth2_grant_type",
            "token",
        }
        has_credentials = any(cfg.get(key) for key in credential_keys)
        if not secret_name and has_credentials and create_secret:
            secret_name = "datus_iceberg"
        if not secret_name:
            return None

        secret_name = self._safe_identifier(secret_name, "iceberg_secret_name")
        if not create_secret:
            return secret_name

        secret_option_map = {
            "client_id": "CLIENT_ID",
            "client_secret": "CLIENT_SECRET",
            "oauth2_server_uri": "OAUTH2_SERVER_URI",
            "oauth2_scope": "OAUTH2_SCOPE",
            "oauth2_grant_type": "OAUTH2_GRANT_TYPE",
            "token": "TOKEN",
        }
        secret_parts = ["TYPE iceberg"]
        for cfg_key, sql_name in secret_option_map.items():
            option = self._sql_option(sql_name, cfg.get(cfg_key))
            if option:
                secret_parts.append(option)
        if len(secret_parts) == 1:
            return None

        self.connection.execute("CREATE OR REPLACE SECRET " + secret_name + " (" + ", ".join(secret_parts) + ")")
        return secret_name

    def _setup_iceberg(self) -> None:
        """Attach an Iceberg REST catalog for DuckDB-as-query-engine mode."""
        if not self.connection:
            return

        cfg = self.iceberg_config
        catalog_alias = self._safe_identifier(cfg.get("catalog_alias") or "lake", "catalog_alias")
        catalog_uri = cfg.get("catalog_uri") or cfg.get("iceberg_catalog_uri") or cfg.get("endpoint")
        warehouse = cfg.get("warehouse")
        if not catalog_uri:
            raise DatusException(
                ErrorCode.DB_CONNECTION_FAILED,
                message_args={"error_message": "DuckDB iceberg config requires catalog_uri"},
            )
        if not warehouse:
            raise DatusException(
                ErrorCode.DB_CONNECTION_FAILED,
                message_args={"error_message": "DuckDB iceberg config requires warehouse"},
            )

        self._load_extension("httpfs")
        self._load_extension("iceberg")

        iceberg_secret_name = self._create_iceberg_secret_if_needed(cfg)

        key_id = cfg.get("s3_access_key_id") or cfg.get("aws_access_key_id")
        secret = cfg.get("s3_secret_access_key") or cfg.get("aws_secret_access_key")
        region = cfg.get("s3_region") or cfg.get("aws_region") or "us-east-1"
        provider = str(cfg.get("s3_provider") or cfg.get("aws_provider") or "").strip().lower()
        endpoint = cfg.get("s3_endpoint")
        url_style = cfg.get("s3_url_style") or cfg.get("url_style")
        use_ssl = self._s3_use_ssl(cfg, endpoint)

        if provider:
            provider = self._safe_identifier(provider, "s3_provider")
            secret_parts = [
                "TYPE s3",
                f"PROVIDER {provider}",
                f"REGION {self._sql_literal(region)}",
            ]
            if endpoint:
                endpoint_value = str(endpoint).removeprefix("http://").removeprefix("https://")
                secret_parts.append(f"ENDPOINT {self._sql_literal(endpoint_value)}")
            if url_style:
                secret_parts.append(f"URL_STYLE {self._sql_literal(url_style)}")
            secret_parts.append("USE_SSL " + ("true" if use_ssl else "false"))
            self.connection.execute("CREATE OR REPLACE SECRET datus_s3 (" + ", ".join(secret_parts) + ")")
        elif key_id and secret:
            secret_parts = [
                "TYPE s3",
                f"KEY_ID {self._sql_literal(key_id)}",
                f"SECRET {self._sql_literal(secret)}",
                f"REGION {self._sql_literal(region)}",
            ]
            if endpoint:
                endpoint_value = str(endpoint).removeprefix("http://").removeprefix("https://")
                secret_parts.append(f"ENDPOINT {self._sql_literal(endpoint_value)}")
            if url_style:
                secret_parts.append(f"URL_STYLE {self._sql_literal(url_style)}")
            secret_parts.append("USE_SSL " + ("true" if use_ssl else "false"))
            self.connection.execute("CREATE OR REPLACE SECRET datus_s3 (" + ", ".join(secret_parts) + ")")

        attach_options = [
            "TYPE iceberg",
            f"ENDPOINT {self._sql_literal(catalog_uri)}",
        ]
        if iceberg_secret_name:
            attach_options.append(f"SECRET {iceberg_secret_name}")

        option_aliases = {
            "endpoint_type": "ENDPOINT_TYPE",
            "default_region": "DEFAULT_REGION",
            "authorization_type": "AUTHORIZATION_TYPE",
            "access_delegation_mode": "ACCESS_DELEGATION_MODE",
            "support_nested_namespaces": "SUPPORT_NESTED_NAMESPACES",
            "support_stage_create": "SUPPORT_STAGE_CREATE",
            "max_table_staleness": "MAX_TABLE_STALENESS",
            "purge_requested": "PURGE_REQUESTED",
        }
        has_catalog_auth = bool(iceberg_secret_name or cfg.get("authorization_type") or cfg.get("endpoint_type"))
        if not has_catalog_auth:
            if not cfg.get("authorization_type"):
                attach_options.append("AUTHORIZATION_TYPE none")
            if not cfg.get("access_delegation_mode"):
                attach_options.append("ACCESS_DELEGATION_MODE none")
        for cfg_key, sql_name in option_aliases.items():
            option = self._sql_option(sql_name, cfg.get(cfg_key))
            if option:
                attach_options.append(option)
        attach_options.append(
            "READ_ONLY " + ("true" if self._bool_value(cfg.get("read_only"), default=False) else "false")
        )
        self.connection.execute(
            f"ATTACH {self._sql_literal(warehouse)} AS {catalog_alias} (" + ", ".join(attach_options) + ")"
        )

    @override
    def close(self):
        """Close the database connection."""
        with self._lock:
            if self.connection is not None:
                try:
                    self.connection.close()
                except Exception as e:
                    logger.warning(f"Error closing DuckDB connection: {e}")
                finally:
                    self.connection = None

    @override
    @_serialised
    def test_connection(self) -> bool:
        """Test the database connection."""
        opened_here = self.connection is None
        try:
            self.connect()
            self.connection.execute("SELECT 1").fetchone()
            return True
        except DatusException:
            raise
        except Exception as e:
            raise DatusException(
                ErrorCode.DB_CONNECTION_FAILED,
                message_args={"error_message": str(e)},
            ) from e
        finally:
            if opened_here:
                self.close()

    def _handle_exception(self, e: Exception, sql: str = "") -> DatusException:
        """Handle DuckDB exceptions and map to appropriate Datus ErrorCode."""
        if isinstance(e, DatusException):
            return e

        error_msg = str(e).lower()

        # Check for common error patterns
        if "syntax error" in error_msg or "parser error" in error_msg:
            return DatusException(
                ErrorCode.DB_EXECUTION_SYNTAX_ERROR,
                message_args={"sql": sql, "error_message": str(e)},
            )
        elif "table" in error_msg and "does not exist" in error_msg:
            return DatusException(
                ErrorCode.DB_TABLE_NOT_EXISTS,
                message_args={"table_name": sql, "error_message": str(e)},
            )
        elif "constraint" in error_msg or "unique" in error_msg:
            return DatusException(
                ErrorCode.DB_CONSTRAINT_VIOLATION,
                message_args={"sql": sql, "error_message": str(e)},
            )
        elif "timeout" in error_msg:
            return DatusException(
                ErrorCode.DB_EXECUTION_TIMEOUT,
                message_args={"sql": sql, "error_message": str(e)},
            )
        else:
            return DatusException(
                ErrorCode.DB_EXECUTION_ERROR,
                message_args={"sql": sql, "error_message": str(e)},
            )

    def _execute_write(self, sql: str, *, refresh_schema: bool = False):
        # Cancellation can arrive during a successful native open as well as backoff.
        cancelled = DUCKDB_CANCEL.get()
        if self._close_after_use and cancelled is not None and cancelled.is_set():
            raise InterruptedError("SQL execution was cancelled")
        result = self.connection.execute(sql)
        if self._close_after_use and refresh_schema:
            # DROP SCHEMA can move the native session back to main. Persist the
            # effective schema before the outer operation releases this session.
            self.schema_name = self.connection.execute("SELECT current_schema()").fetchone()[0]
            self._bound_schema.set(self.schema_name)
        return result

    @override
    @_serialised
    def execute_insert(self, sql: str) -> ExecuteSQLResult:
        """Execute an INSERT SQL statement."""
        try:
            self.connect(for_write=True)
            result = self._execute_write(sql)
            # Check if result has a description (i.e., returns rows)
            if getattr(result, "description", None):
                fetched = result.fetchone()
                row_count = fetched[0] if fetched else 0
            else:
                # For DML without result set, use rowcount
                row_count = getattr(self.connection, "rowcount", 0) or 0
            return ExecuteSQLResult(
                success=True,
                sql_query=sql,
                sql_return=str(row_count),
                row_count=row_count,
            )
        except Exception as e:
            ex = self._handle_exception(e, sql)
            return ExecuteSQLResult(
                success=False,
                error=str(ex),
                sql_query=sql,
            )

    @override
    @_serialised
    def execute_update(self, sql: str) -> ExecuteSQLResult:
        """Execute an UPDATE SQL statement."""
        try:
            self.connect(for_write=True)
            result = self._execute_write(sql)
            # Check if result has a description (i.e., returns rows)
            if getattr(result, "description", None):
                fetched = result.fetchone()
                row_count = fetched[0] if fetched else 0
            else:
                # For DML without result set, use rowcount
                row_count = getattr(self.connection, "rowcount", 0) or 0
            return ExecuteSQLResult(
                success=True,
                sql_query=sql,
                sql_return=str(row_count),
                row_count=row_count,
            )
        except Exception as e:
            ex = self._handle_exception(e, sql)
            return ExecuteSQLResult(
                success=False,
                error=str(ex),
                sql_query=sql,
            )

    @override
    @_serialised
    def execute_delete(self, sql: str) -> ExecuteSQLResult:
        """Execute a DELETE SQL statement."""
        try:
            self.connect(for_write=True)
            result = self._execute_write(sql)
            # Check if result has a description (i.e., returns rows)
            if getattr(result, "description", None):
                fetched = result.fetchone()
                row_count = fetched[0] if fetched else 0
            else:
                # For DML without result set, use rowcount
                row_count = getattr(self.connection, "rowcount", 0) or 0
            return ExecuteSQLResult(
                success=True,
                sql_query=sql,
                sql_return=str(row_count),
                row_count=row_count,
            )
        except Exception as e:
            ex = self._handle_exception(e, sql)
            return ExecuteSQLResult(
                success=False,
                error=str(ex),
                sql_query=sql,
            )

    @override
    @_serialised
    def execute_ddl(self, sql: str) -> ExecuteSQLResult:
        """Execute a DDL SQL statement.

        DuckDB-Iceberg does not natively support CREATE OR REPLACE TABLE.
        For that extension, the connector emulates it with DROP + CREATE
        inside an explicit transaction.
        """
        try:
            self.connect(for_write=True)
            try:
                self._execute_write(sql, refresh_schema=True)
            except Exception as e:
                rewritten_sql = None
                if self.iceberg_config and "create or replace not supported in duckdb-iceberg" in str(e).lower():
                    rewritten_sql = self._rewrite_iceberg_create_or_replace_table(sql)
                if rewritten_sql is None:
                    raise
                try:
                    self.connection.execute("BEGIN")
                    self.connection.execute(rewritten_sql)
                    self.connection.execute("COMMIT")
                except Exception as rewrite_error:
                    try:
                        self.connection.execute("ROLLBACK")
                    except Exception as rollback_error:
                        logger.warning(
                            "Failed to rollback DuckDB-Iceberg CREATE OR REPLACE emulation: %s",
                            rollback_error,
                        )
                    raise RuntimeError(
                        "DuckDB-Iceberg CREATE OR REPLACE TABLE emulation failed; "
                        f"original error: {e}; rewrite error: {rewrite_error}"
                    ) from e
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
        """Execute a SELECT query.

        Each call uses a fresh ``cursor()`` so its result handle is
        independent — defence in depth on top of the connector-level lock,
        so a future regression that drops the lock can't silently return
        rows that belong to a sibling query whose state was just reset.
        """

        def timeout_result(error: str = "Query deadline expired before SQL execution.") -> ExecuteSQLResult:
            return ExecuteSQLResult(
                success=False, error=error, error_code=ErrorCode.DB_EXECUTION_TIMEOUT.code, sql_query=sql
            )

        cursor = None
        acquired = False
        deadline = query_deadline_monotonic
        watcher = None
        done = threading.Event() if deadline is not None or query_timeout_seconds is not None else None
        expired = threading.Event() if done is not None else None

        def interrupt_at_deadline() -> None:
            if done.wait(max(0.0, deadline - time.monotonic())):
                return
            expired.set()
            # DuckDB may reset an interrupt issued just before execution starts.
            while not done.is_set():
                cursor.interrupt()
                done.wait(0.02)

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
                acquired = self._acquire_operation()
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return timeout_result()
                acquired = self._acquire_operation(timeout=remaining)
                if not acquired or deadline <= time.monotonic():
                    return timeout_result()

            self.connect(deadline=deadline, for_write=self._requires_write(sql))
            # DuckDB cursors are independent sessions and do not inherit SET
            # schema/USE. Copy the native session's effective search path.
            search_path = self.connection.execute("SELECT current_setting('search_path')").fetchone()[0]
            cursor = self.connection.cursor()
            cursor.execute(f"SET search_path={self._sql_literal(search_path)}")
            if deadline is not None:
                if deadline <= time.monotonic():
                    return timeout_result()
                thread = threading.Thread(target=interrupt_at_deadline, daemon=True)
                thread.start()
                watcher = thread

            result = cursor.execute(sql)

            if result_format in {"csv", "pandas"}:
                df = result.df()
                sql_return = df.to_csv(index=False) if result_format == "csv" else df
                row_count = len(df)
            elif result_format == "arrow":
                sql_return = result.fetch_arrow_table()
                row_count = sql_return.num_rows
            else:  # list
                rows = result.fetchall()
                columns = [desc[0] for desc in result.description]
                sql_return = [dict(zip(columns, row)) for row in rows]
                row_count = len(rows)

            if deadline is not None and time.monotonic() >= deadline:
                return timeout_result("Query deadline expired after fetching rows.")
            return ExecuteSQLResult(
                success=True,
                sql_query=sql,
                sql_return=sql_return,
                row_count=row_count,
                result_format=result_format,
            )
        except duckdb.InterruptException as exc:
            if expired is not None and expired.is_set():
                return timeout_result(str(exc))
            return ExecuteSQLResult(success=False, error=str(self._handle_exception(exc, sql)), sql_query=sql)
        except DatusDbException as exc:
            return ExecuteSQLResult(success=False, error=str(exc), sql_query=sql)
        except Exception as e:
            ex = self._handle_exception(e, sql)
            return ExecuteSQLResult(
                success=False,
                error=str(ex),
                error_code=ex.code.code
                if ex.code in (ErrorCode.DB_FILE_LOCKED, ErrorCode.DB_EXECUTION_TIMEOUT)
                else None,
                sql_query=sql,
            )
        finally:
            try:
                if watcher is not None:
                    done.set()
                    watcher.join()
                if cursor is not None:
                    cursor.close()
            finally:
                if acquired:
                    self._release_operation()

    @override
    def execute_pandas(self, sql: str) -> ExecuteSQLResult:
        """Execute query and return pandas DataFrame."""
        return self.execute_query(sql, result_format="pandas")

    @override
    def execute_csv(self, sql: str) -> ExecuteSQLResult:
        """Execute query and return CSV format."""
        return self.execute_query(sql, result_format="csv")

    @override
    @_serialised
    def execute_queries(self, queries: List[str]) -> List[Any]:
        """Execute multiple queries."""
        results = []
        for_write = self._read_only_queries and any(self._requires_write(query) for query in queries)
        self.connect(for_write=for_write)
        try:
            for query in queries:
                result = self.connection.execute(query)
                if result.description:
                    rows = result.fetchall()
                    columns = [desc[0] for desc in result.description]
                    results.append([dict(zip(columns, row)) for row in rows])
                else:
                    results.append(0)
        except Exception as e:
            raise self._handle_exception(e, "\n".join(queries))
        return results

    @override
    @_serialised
    def execute_content_set(self, sql_query: str) -> ExecuteSQLResult:
        """Execute SET/USE commands."""
        try:
            self.connect()
            self._execute_write(sql_query, refresh_schema=True)

            # Parse context switch
            from datus.utils.sql_utils import parse_context_switch

            switch_context = parse_context_switch(sql=sql_query, dialect=self.dialect)
            if switch_context:
                if database_name := switch_context.get("database_name"):
                    self.database_name = database_name
                if not self._close_after_use and (schema_name := switch_context.get("schema_name")):
                    self.schema_name = schema_name

            return ExecuteSQLResult(
                success=True,
                sql_query=sql_query,
                sql_return="Success",
                row_count=0,
            )
        except Exception as e:
            ex = self._handle_exception(e, sql_query)
            return ExecuteSQLResult(
                success=False,
                error=str(ex),
                sql_query=sql_query,
            )

    @staticmethod
    def _qualify_name(table: str, real_db: str, real_schema: str, arg_db: str, arg_schema: str) -> str:
        """Prefix ``table`` with the database/schema levels the caller did not pin down.

        ``real_db``/``real_schema`` are the row's actual coordinates; ``arg_db``/``arg_schema``
        are the caller's *original* arguments. A level is prepended only when the caller left it
        blank, yielding ``[db.][schema.]table`` so an unscoped listing stays addressable.
        """
        parts: List[str] = []
        if not arg_db and real_db:
            parts.append(real_db)
        if not arg_schema and real_schema:
            parts.append(real_schema)
        parts.append(table)
        return ".".join(parts)

    @override
    @_serialised
    def get_tables(self, catalog_name: str = "", database_name: str = "", schema_name: str = "") -> List[str]:
        """Get qualified table names (``[db.][schema.]table`` for levels not given by the caller)."""
        self.connect()
        sql = "SELECT database_name, schema_name, table_name FROM duckdb_tables() WHERE database_name != 'system'"
        if database_name:
            sql += f" AND database_name = '{database_name}'"
        if schema_name:
            sql += f" AND schema_name = '{schema_name}'"

        result = self.connection.execute(sql)
        return [self._qualify_name(row[2], row[0], row[1], database_name, schema_name) for row in result.fetchall()]

    @override
    @_serialised
    def get_views(self, catalog_name: str = "", database_name: str = "", schema_name: str = "") -> List[str]:
        """Get qualified view names (``[db.][schema.]view`` for levels not given by the caller)."""
        self.connect()
        # Keep the historical query scope (current db/schema when unspecified); qualification still
        # uses the caller's *original* args so an unscoped call surfaces the resolved db/schema.
        eff_db = database_name or self.database_name
        eff_schema = schema_name or self.schema_name
        sql = "SELECT database_name, schema_name, view_name FROM duckdb_views() WHERE database_name != 'system'"
        if eff_db:
            sql += f" AND database_name = '{eff_db}'"
        if eff_schema:
            sql += f" AND schema_name = '{eff_schema}'"

        result = self.connection.execute(sql)
        return [self._qualify_name(row[2], row[0], row[1], database_name, schema_name) for row in result.fetchall()]

    @override
    @_serialised
    def get_databases(self, catalog_name: str = "", include_sys: bool = False) -> List[str]:
        """Get list of database names."""
        self.connect()
        sql = "SELECT database_name FROM duckdb_databases()"
        if not include_sys:
            sql += " WHERE database_name not in ('system', 'temp')"

        result = self.connection.execute(sql)
        return [row[0] for row in result.fetchall()]

    @override
    def full_name(
        self, catalog_name: str = "", database_name: str = "", schema_name: str = "main", table_name: str = ""
    ) -> str:
        if database_name:
            if schema_name:
                return f'"{database_name}"."{schema_name}"."{table_name}"'
            return f'"{database_name}"."{table_name}"'
        return f'"{schema_name}"."{table_name}"' if schema_name else table_name

    @override
    @_serialised
    def get_schemas(self, catalog_name: str = "", database_name: str = "", include_sys: bool = False) -> List[str]:
        self.connect()
        sql = "SELECT schema_name FROM duckdb_schemas()"
        has_where = False
        database_name = database_name or self.database_name
        if database_name:
            sql += f" WHERE database_name='{database_name}'"
            has_where = True

        if not include_sys:
            sys_schemas = list(self._sys_schemas())
            if not has_where:
                sql += list_to_in_str(" WHERE schema_name NOT IN", sys_schemas)
            else:
                sql += list_to_in_str(" AND schema_name NOT IN", sys_schemas)

        result = self.connection.execute(sql)
        return [row[0] for row in result.fetchall()]

    @override
    def _sys_schemas(self) -> Set[str]:
        return {"system", "temp", "information_schema"}

    @override
    @_serialised
    def do_switch_context(self, catalog_name: str = "", database_name: str = "", schema_name: str = ""):
        self.connect()
        if schema_name:
            self.connection.execute(f'USE "{schema_name}"')

    @override
    def get_tables_with_ddl(
        self, catalog_name: str = "", database_name: str = "", schema_name: str = "", tables: Optional[List[str]] = None
    ) -> List[Dict[str, str]]:
        """Get tables with DDL definitions."""
        filter_tables = self._reset_filter_tables(
            tables, catalog_name=catalog_name, database_name=database_name, schema_name=schema_name
        )
        return self._get_meta_with_ddl(
            database_name=database_name,
            schema_name=schema_name,
            _type="table",
            filter_tables=filter_tables,
        )

    @_serialised
    def _get_meta_with_ddl(
        self,
        database_name: str = "",
        schema_name: str = "",
        _type: str = "",
        filter_tables: Optional[List[str]] = None,
    ) -> List[Dict[str, str]]:
        """Get metadata with DDL for tables or views."""
        self.connect()
        metadata_names = _metadata_names(_type)
        sql_field = "" if not metadata_names.has_sql_field else ', "sql"'
        query_sql = (
            f"SELECT database_name, schema_name, {metadata_names.name_field}{sql_field}"
            f" FROM {metadata_names.info_table}() WHERE database_name != 'system'"
        )
        database_name = database_name or self.database_name
        schema_name = schema_name or self.schema_name
        if database_name:
            query_sql += f" AND database_name = '{database_name}'"
        if schema_name:
            query_sql += f" AND schema_name = '{schema_name}'"

        result_set = self.connection.execute(query_sql)
        rows = result_set.fetchall()
        columns = [desc[0] for desc in result_set.description]

        result = []
        for row in rows:
            row_dict = dict(zip(columns, row))
            table_name = str(row_dict[metadata_names.name_field])
            full_name = self.full_name(
                database_name=str(row_dict["database_name"]),
                schema_name=str(row_dict["schema_name"]),
                table_name=table_name,
            )
            if not database_name:
                full_name = ".".join(full_name.split(".")[1:])
            if filter_tables and full_name not in filter_tables:
                continue

            result.append(
                {
                    "identifier": self.identifier(
                        database_name=str(row_dict["database_name"]),
                        schema_name=str(row_dict["schema_name"]),
                        table_name=table_name,
                    ),
                    "catalog_name": "",
                    "database_name": row_dict["database_name"],
                    "schema_name": row_dict["schema_name"],
                    "table_name": table_name,
                    "definition": row_dict.get("sql", ""),
                    "table_type": _type,
                }
            )
        return result

    @override
    def get_views_with_ddl(
        self, catalog_name: str = "", database_name: str = "", schema_name: str = ""
    ) -> List[Dict[str, str]]:
        """Get views with DDL definitions."""
        return self._get_meta_with_ddl(
            database_name=database_name,
            schema_name=schema_name,
            _type="view",
        )

    @override
    @_serialised
    def get_sample_rows(
        self,
        tables: Optional[List[str]] = None,
        top_n: int = 5,
        catalog_name: str = "",
        database_name: str = "",
        schema_name: str = "",
        table_type: TABLE_TYPE = "table",
    ) -> List[Dict[str, str]]:
        """Get sample values from tables."""
        self.connect()
        try:
            samples = []
            if tables:
                logger.debug(f"Getting sample data from tables {tables} LIMIT {top_n}")
                for table_name in tables:
                    if schema_name:
                        if database_name:
                            prefix = f'"{database_name}"."{schema_name}"'
                        else:
                            prefix = f'"{schema_name}"'
                    else:
                        prefix = "" if not schema_name else f'"{schema_name}"'
                    if prefix:
                        query = f"""SELECT * FROM {prefix}."{table_name}" LIMIT {top_n}"""
                    else:
                        query = f"""SELECT * FROM "{table_name}" LIMIT {top_n}"""

                    result = self.connection.execute(query)
                    df = result.df()
                    if len(df) > 0:
                        samples.append(
                            {
                                "catalog_name": "",
                                "database_name": database_name,
                                "table_name": table_name,
                                "schema_name": schema_name,
                                "sample_rows": df.to_csv(index=False),
                            }
                        )
            else:
                tables_with_ddl = []
                if table_type == "mv":
                    return []
                if table_type in ("full", "table"):
                    tables_with_ddl.extend(
                        self.get_tables_with_ddl(database_name=database_name, schema_name=schema_name)
                    )
                if table_type in ("full", "view"):
                    tables_with_ddl.extend(
                        self.get_views_with_ddl(database_name=database_name, schema_name=schema_name)
                    )
                for table in tables_with_ddl:
                    query = (
                        f'SELECT * FROM "{table["database_name"]}"."{table["schema_name"]}"."{table["table_name"]}" '
                        f"LIMIT {top_n}"
                    )
                    result = self.connection.execute(query)
                    df = result.df()
                    if len(df) > 0:
                        samples.append(
                            {
                                "catalog_name": "",
                                "database_name": table["database_name"],
                                "table_name": table["table_name"],
                                "schema_name": table["schema_name"],
                                "sample_rows": df.to_csv(index=False),
                            }
                        )
            return samples
        except DatusException:
            raise
        except Exception as e:
            raise DatusException(
                ErrorCode.DB_EXECUTION_ERROR,
                message_args={
                    "error_message": str(e),
                },
            ) from e

    @override
    @_serialised
    def get_schema(
        self, catalog_name: str = "", database_name: str = "", schema_name: str = "", table_name: str = ""
    ) -> List[Dict[str, str]]:
        """Get schema information for a table."""
        if not table_name:
            return []

        self.connect()
        database_name = database_name or self.database_name
        schema_name = schema_name or self.schema_name or "main"
        full_name = self.full_name(database_name=database_name, schema_name=schema_name, table_name=table_name)

        escaped_name = full_name.replace("'", "''")
        sql = f"PRAGMA table_info('{escaped_name}')"
        try:
            try:
                result = self.connection.execute(sql)
            except duckdb.CatalogException:
                # In common single-file DuckDB usage, callers may pass the
                # connector's logical/current database name even though PRAGMA
                # resolution only needs "schema.table". Retry without the
                # database qualifier before surfacing the error.
                if database_name:
                    fallback_full_name = self.full_name(schema_name=schema_name, table_name=table_name)
                    fallback_sql = f"PRAGMA table_info('{fallback_full_name}')"
                    logger.warning(
                        "DuckDB get_schema retrying without database qualification: "
                        "database_name=%r schema_name=%r table_name=%r original=%r fallback=%r",
                        database_name,
                        schema_name,
                        table_name,
                        full_name,
                        fallback_full_name,
                    )
                    result = self.connection.execute(fallback_sql)
                    sql = fallback_sql
                else:
                    raise
            rows = result.fetchall()
            columns = [desc[0] for desc in result.description]
            # Normalize field names to match standard schema
            schema_list = []
            for row in rows:
                row_dict = dict(zip(columns, row))
                # Convert notnull to nullable and dflt_value to default_value
                normalized = {
                    "cid": row_dict.get("cid"),
                    "name": row_dict.get("name"),
                    "type": row_dict.get("type"),
                    "nullable": not bool(row_dict.get("notnull", 0)),  # Invert notnull to nullable
                    "default_value": row_dict.get("dflt_value"),  # Rename dflt_value to default_value
                    "pk": row_dict.get("pk"),
                }
                schema_list.append(normalized)
            return schema_list
        except DatusException as e:
            if "error_message" in e.message_args:
                message = e.message_args["error_message"]
            else:
                message = e.message
            raise DatusException(ErrorCode.DB_QUERY_METADATA_FAILED, message=message)
        except Exception as e:
            raise DatusException(
                ErrorCode.DB_QUERY_METADATA_FAILED,
                message_args={"error_message": str(e), "sql": sql},
            ) from e

    def to_dict(self) -> Dict[str, Any]:
        """Convert connector to serializable dictionary."""
        return {"db_type": DBType.DUCKDB, "db_path": self.db_path}

    def get_type(self) -> str:
        return DBType.DUCKDB

    # ==================== MigrationTargetMixin ====================

    def describe_migration_capabilities(self) -> Dict[str, Any]:
        return {
            "supported": True,
            "dialect_family": "duckdb",
            "requires": [],  # DuckDB is single-node; no distribution required
            "forbids": [
                "DUPLICATE KEY (StarRocks-only)",
                "DISTRIBUTED BY HASH ... BUCKETS (StarRocks-only)",
                "ENGINE = ... (MySQL/ClickHouse syntax)",
            ],
            "type_hints": {
                "unbounded VARCHAR": "VARCHAR (no length limit)",
                "TEXT": "VARCHAR",
                "JSON": "JSON (native type)",
                "JSONB": "JSON",
                "VARIANT": "JSON (Snowflake VARIANT maps to native JSON)",
                "HUGEINT": "HUGEINT (native 128-bit integer)",
                "LARGEINT": "HUGEINT",
                "LIST<T>": "T[] (DuckDB array syntax)",
                "STRUCT": "STRUCT(field_name field_type, ...)",
                "MAP": "MAP(key_type, value_type)",
                "BOOLEAN": "BOOLEAN",
                "TIMESTAMP WITH TIME ZONE": "TIMESTAMPTZ",
            },
            "example_ddl": (
                "CREATE TABLE main.t (\n"
                "  id BIGINT,\n"
                "  name VARCHAR,\n"
                "  tags VARCHAR[],\n"
                "  payload JSON,\n"
                "  created_at TIMESTAMP\n"
                ")"
            ),
        }

    def suggest_table_layout(self, columns: List[Dict[str, Any]]) -> Dict[str, Any]:
        # DuckDB is embedded/single-node — no distribution keys or partition hints needed.
        return {}

    def validate_ddl(self, ddl: str) -> List[str]:
        import re as _re

        errors: List[str] = []
        upper = ddl.upper()
        # Match across arbitrary whitespace (spaces, tabs, newlines) so irregular
        # formatting still trips the dialect checks — e.g. `ENGINE   =` and
        # `DISTRIBUTED\nBY` should both be caught.
        if _re.search(r"DUPLICATE\s+KEY", upper):
            errors.append("DUPLICATE KEY is StarRocks-only syntax; DuckDB does not support it")
        if _re.search(r"DISTRIBUTED\s+BY", upper) and "BUCKETS" in upper:
            errors.append("DISTRIBUTED BY ... BUCKETS is StarRocks syntax; DuckDB does not support it")
        if _re.search(r"\bENGINE\s*=", upper):
            errors.append("ENGINE clause is MySQL/ClickHouse syntax; DuckDB does not support it")
        return errors

    def map_source_type(self, source_dialect: str, source_type: str) -> Optional[str]:
        import re as _re

        base = _re.sub(r"\(.*\)", "", source_type.strip().upper()).strip()
        overrides = {
            "JSONB": "JSON",
            "VARIANT": "JSON",
            "SUPER": "JSON",  # Redshift SUPER → DuckDB JSON
            "OBJECT": "JSON",  # Snowflake OBJECT → DuckDB JSON
        }
        return overrides.get(base)
