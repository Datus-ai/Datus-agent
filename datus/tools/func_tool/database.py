# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.
# -*- coding: utf-8 -*-
import asyncio
import csv
import hashlib
import io
import ipaddress
import json
import os
import re
import threading
import time
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Union

from agents import FunctionTool, Tool
from datus_db_core import BaseSqlConnector, connector_registry

from datus.configuration.agent_config import AgentConfig
from datus.observability.mcp import mark_failure, mcp_step, record_result
from datus.schemas.agent_models import SubAgentConfig
from datus.schemas.node_models import ExecuteSQLResult
from datus.storage.kb_retrieval import metadata_fts_enabled
from datus.storage.schema_metadata import create_metadata_rag
from datus.storage.schema_metadata.store import SchemaWithValueRAG
from datus.storage.semantic_dataset.store import SemanticDatasetRAG
from datus.tools.db_impersonation import (
    configured_datasource,
    current_db_impersonation,
    datasource_uses_impersonation,
    impersonation_refusal,
    resolve_datasource_impersonation,
)
from datus.tools.db_tools.capabilities import (
    get_dialect_operations,
    get_effective_capabilities,
    supports_namespace,
)
from datus.tools.db_tools.config import SQLiteConfig
from datus.tools.db_tools.connection_scope import (
    adapter_impersonation_scope,
    borrow_connector,
    connection_scope,
    drain_connections,
)
from datus.tools.db_tools.data_file_loader import (
    LOCAL_FILES_DATASOURCE,
    DataFileError,
    default_conversion_cache_dir,
    find_file_reading_functions,
    inspect_file,
    load_file,
    quote_identifier,
    registered_objects,
    unresolved_table_references,
)
from datus.tools.db_tools.database_import import (
    DatabaseImportError,
    import_duckdb_file,
    read_generator_meta,
)
from datus.tools.db_tools.datasource_plan import DatasourcePlanError, plan_from_ddl
from datus.tools.db_tools.datasource_quality import QualityChecker, summarize
from datus.tools.db_tools.db_manager import DBManager, db_manager_instance
from datus.tools.func_tool.base import (
    FuncToolResult,
    QueryToolResult,
    parse_tool_args,
    trans_to_function_tool,
    write_back_tool_args,
)
from datus.tools.func_tool.bulk_query_tools import BulkQueryTools
from datus.tools.read_observer import ReadObservation, notify_read
from datus.tools.registry.contracts import tool_contract
from datus.utils.compress_utils import DataCompressor
from datus.utils.config_utils import coerce_bool
from datus.utils.constants import DBType, SQLType
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import get_logger
from datus.utils.mcp_decorators import mcp_tool, mcp_tool_class
from datus.utils.result_pagination import SnapshotStore, list_page, native_pagination, validate_page
from datus.utils.sql_utils import METADATA_TABLE_FIELDS, metadata_table_key, parse_dialect, parse_table_name_parts

if TYPE_CHECKING:
    from datus.tools.policy_runtime import MetadataFilter

logger = get_logger(__name__)

# Default Agent wait after approval, independently of driver/server deadlines.
SQL_TOOL_TIMEOUT_SECONDS = 300.0
SQL_PREVIEW_ROW_THRESHOLD = 50
# Estimated tokens, about 2048 real ones.
SQL_PREVIEW_TOKEN_THRESHOLD = 3584
_SQL_TOOL_MAX_TIMEOUT_ENV = "DATUS_SQL_TOOL_MAX_TIMEOUT_SECONDS"
_sql_query_timeout: ContextVar[int | None] = ContextVar("sql_query_timeout", default=None)


@dataclass
class _SqlToolExecutionState:
    deadline_monotonic: float
    timed_out: bool = False


_sql_tool_state: ContextVar[Optional[_SqlToolExecutionState]] = ContextVar("sql_tool_state", default=None)


def _timeout_result(context, seconds, override):
    # Cancelling to_thread stops waiting, not the database driver. A mutation
    # may still finish, so callers must check its outcome before retrying.
    if context is not None:
        context._datus_tool_status = "timeout"
    guidance = (
        "Do not retry write statements without checking their outcome."
        if override is None
        else "Check its outcome before retrying the query."
    )
    return FuncToolResult(
        success=0,
        error=(f"SQL tool timed out after {seconds:g} seconds. Database execution may still be running. {guidance}"),
    ).model_dump(mode="json")


def _sql_tool_max_timeout() -> int:
    value = os.getenv(_SQL_TOOL_MAX_TIMEOUT_ENV, "").strip()
    if not value:
        return int(SQL_TOOL_TIMEOUT_SECONDS)
    if not (value.isascii() and value.isdecimal()) or int(value) < SQL_TOOL_TIMEOUT_SECONDS:
        raise ValueError(f"{_SQL_TOOL_MAX_TIMEOUT_ENV} must be an integer >= {SQL_TOOL_TIMEOUT_SECONDS:g}")
    return int(value)


def _parse_profile_text(text: str):
    """A PROFILE as the model writes it: JSON, or the Python dict literal ``gen.py`` would hold.

    ``gen.py`` profiles carry tuples (``"range": (9, 320)``) and trailing commas, which are not
    JSON; ``ast.literal_eval`` accepts exactly the literal subset and nothing executable.
    """
    import ast

    try:
        return json.loads(text)
    except ValueError:
        return ast.literal_eval(text.strip())


# One warning per project is enough: DBFuncTool is rebuilt per session and per
# sub-agent, and repeating this on every construction would bury it.
_STALE_PROJECTION_WARNED: Set[str] = set()


def _warn_once_if_projection_is_stale(agent_config: Any) -> None:
    """Tell the user their semantic YAML has not been projected yet."""
    project = str(getattr(agent_config, "project_name", "") or "")
    if project in _STALE_PROJECTION_WARNED:
        return
    try:
        from datus.storage.semantic_dataset.store import SYNC_YAML_HINT, semantic_projection_is_stale

        if semantic_projection_is_stale(agent_config):
            _STALE_PROJECTION_WARNED.add(project)
            logger.warning(SYNC_YAML_HINT)
    except Exception as exc:  # noqa: BLE001 - a hint must never break tool setup
        logger.debug(f"Unable to check the semantic dataset projection: {exc}")


@dataclass
class TableCoordinate:
    catalog: str = ""
    database: str = ""
    schema: str = ""
    table: str = ""


@dataclass(frozen=True)
class ScopedTablePattern:
    raw: str
    catalog: str = ""
    database: str = ""
    schema: str = ""
    table: str = ""

    def matches(self, coordinate: TableCoordinate) -> bool:
        return all(
            _pattern_matches(getattr(self, field), getattr(coordinate, field))
            for field in ("catalog", "database", "schema", "table")
        )


def _pattern_matches(pattern: str, value: str) -> bool:
    if not pattern or pattern in ("*", "%"):
        return True
    if not value:
        # Empty value means the field could not be resolved from either the SQL
        # or connector defaults (e.g. catalog_name not set).  Treat as a wildcard
        # so that scope checking only enforces fields we can actually verify.
        return True
    normalized_pattern = pattern.replace("%", "*")
    return fnmatchcase(value, normalized_pattern)


def canonical_skill_dialect(value: Any) -> str:
    """Map an adapter key or enum to its dialect skill name component."""
    key = getattr(value, "value", value)
    if not isinstance(key, str):
        return ""
    return connector_registry._resolve_key(key.strip()).replace("_", "-")


@mcp_tool_class(
    name="db_tool",
    availability_property="has_db_tools",
)
class DBFuncTool(BulkQueryTools):
    """
    Database function tool that supports dynamic connector switching.

    This class can work in two modes:
    1. Single connector mode (legacy): Pass a single BaseSqlConnector
    2. Multi-connector mode: Pass a DBManager with datasource for dynamic connector lookup

    In multi-connector mode, connectors are cached with LRU eviction to avoid
    repeated lookups while limiting memory usage.
    """

    permission_category: str = "db_tools"

    DEFAULT_CONNECTOR_CACHE_SIZE = 8

    @classmethod
    def create_dynamic(cls, agent_config: AgentConfig, sub_agent_name: Optional[str] = None) -> "DBFuncTool":
        """Create DBFuncTool instance (required by mcp_tool_class contract)."""
        return cls(agent_config=agent_config, sub_agent_name=sub_agent_name)

    @classmethod
    def create_static(
        cls,
        agent_config: AgentConfig,
        sub_agent_name: Optional[str] = None,
        database_name: Optional[str] = None,
    ) -> "DBFuncTool":
        """Create DBFuncTool instance with optional physical database (required by mcp_tool_class contract)."""
        return cls(agent_config=agent_config, default_database=database_name or None, sub_agent_name=sub_agent_name)

    def __init__(
        self,
        connector_or_manager: Union[BaseSqlConnector, DBManager, None] = None,
        agent_config: Optional[AgentConfig] = None,
        *,
        default_datasource: Optional[str] = None,
        default_database: Optional[str] = None,
        sub_agent_name: Optional[str] = None,
        scoped_tables: Optional[Iterable[str]] = None,
        additional_scoped_tables: Optional[Iterable[str]] = None,
        connector_cache_size: int = DEFAULT_CONNECTOR_CACHE_SIZE,
        read_only: bool = False,
        filesystem_root: Optional[str] = None,
        initialize_metadata: bool = True,
    ):
        """
        Initialize DBFuncTool.

        Args:
            connector_or_manager: A single BaseSqlConnector (legacy mode), a DBManager (multi-connector mode),
                                  or None to auto-create a DBManager from agent_config.
            agent_config: Agent configuration (required when connector_or_manager is None or DBManager)
            default_datasource: Datasource key (top-level ``services.datasources`` entry). Overrides
                                ``agent_config.current_datasource`` for connector routing. With a single
                                connector, pass its configured key to identify it to SQL policies.
            default_database: Physical database name. Metadata only (the connector targets the database
                              configured for its datasource); defaults to the datasource config's ``database``.
            sub_agent_name: Optional sub-agent name for scoped context
            scoped_tables: Optional explicit table scope patterns. Cannot be combined with
                           ``scoped_context.tables_by_datasource``; conflicting scopes are rejected.
            additional_scoped_tables: Optional further restriction on table access.
                                      Tables must also match the original scope.
            connector_cache_size: Max lookup entries (LRU), default 8; DBManager owns connection limits
            initialize_metadata: Open schema and semantic search indexes. Direct SQL
                                 callers only need connector scope and policy enforcement.
            filesystem_root: Root that ``load_file_as_table`` resolves relative paths
                       against. Pass the node's own workspace root: a node configured
                       with ``node_config["workspace_root"]`` anchors its filesystem
                       tools there, so leaving this unset would make a path the model
                       just got back from ``glob`` resolve against a different root
                       here. Defaults to ``agent_config.project_root``, which is the
                       same value whenever no override is configured.
            read_only: When True, the write paths (``execute_sql``,
                       ``execute_write``, ``execute_ddl``,
                       ``transfer_query_result``) hard-reject any non-read
                       statement at the tool layer, independent of
                       ``PermissionHooks``. Use for agents whose contract is
                       read-only (Explore, ask_report/dashboard, LLM validators)
                       so the unified write-capable entry point cannot mutate the
                       datasource even when hooks are bypassed (e.g. validators
                       run with ``hooks=None``) or under a permissive profile.
                       This is the per-instance floor only; the ``read_only``
                       property ORs it with ``AgentConfig.sql_read_only``, so
                       passing False does not make the tool writable on a
                       hardened deployment.
        """
        # A grouped scope declares its own default independently of the
        # project's current connection. Keep the live policy config unchanged.
        connector_datasource = default_datasource
        storage_config = agent_config
        if agent_config is not None and sub_agent_name:
            self.agent_config = agent_config
            sub_config = self._load_sub_agent_config(sub_agent_name)
            scope = sub_config.scoped_context if sub_config else None
            if scoped_tables and scope is not None and scope.tables_by_datasource is not None:
                raise DatusException(
                    ErrorCode.COMMON_VALIDATION_FAILED,
                    message="Cannot combine scoped_tables with tables_by_datasource; refusing to widen the run scope.",
                )
            if scope is not None and scope.tables_by_datasource is not None and scope.datasource:
                from copy import copy

                default_datasource = default_datasource or (
                    agent_config.current_datasource
                    if scope.subjects_by_datasource is not None
                    and agent_config.current_datasource in scope.tables_by_datasource
                    else scope.datasource
                )
                if default_datasource not in scope.tables_by_datasource:
                    raise DatusException(
                        ErrorCode.COMMON_VALIDATION_FAILED,
                        message=f"Datasource '{default_datasource}' is outside the scoped context.",
                    )
                storage_config = copy(agent_config)
                storage_config.current_datasource = default_datasource

        if connector_or_manager is None:
            if not agent_config:
                raise ValueError("agent_config is required when connector_or_manager is not provided")
            connector_or_manager = db_manager_instance(agent_config.datasource_configs)

        self._connection_lock = threading.RLock()
        self._borrowed_connections = {}
        self._connector_datasources: Dict[int, str] = {}

        # Determine mode based on input type
        if isinstance(connector_or_manager, DBManager):
            if not agent_config:
                raise ValueError("agent_config is required when using DBManager mode")
            self._db_manager = connector_or_manager
            self._default_datasource = default_datasource or (agent_config.current_datasource if agent_config else "")
            runtime_getter = getattr(agent_config, "runtime_db_context", None)
            runtime = runtime_getter() if callable(runtime_getter) else {}
            self._execution_context = runtime if isinstance(runtime, dict) else {}
            self._default_database = default_database or (
                self._execution_context.get("database", "")
                if self._execution_context.get("datasource") == self._default_datasource
                else ""
            )
            self._datasources = list(agent_config.current_db_configs().keys()) if agent_config else []
            self._connector_cache: OrderedDict[tuple, BaseSqlConnector] = OrderedDict()
            self._connector_cache_size = connector_cache_size
            # Bind the primary connector to (default datasource, default database).
            self._primary_connector = self._resolve_connector(self._default_datasource, self._default_database)
            self._is_multi_connector = True
        else:
            services = getattr(agent_config, "services", None)
            source = default_datasource or getattr(services, "default_datasource", None)
            self._init_single_db_connector(connector_or_manager, source if isinstance(source, str) else "")
            # Project and scope defaults cannot identify a connector supplied by the caller.
            if connector_datasource and connector_datasource.strip():
                self._track_connector(connector_or_manager, connector_datasource)

        self.compressor = DataCompressor()
        self.agent_config = agent_config
        self.sub_agent_name = sub_agent_name
        # Backing field for the ``read_only`` property: this instance's own
        # posture, before the deployment-wide switch is ORed in.
        self._read_only = read_only
        self._filesystem_root = filesystem_root
        self._field_order = self._determine_field_order()
        self._scoped_patterns = self._load_scoped_patterns(scoped_tables)
        self._tables_by_datasource = None
        self._explicit_subject_sources = False
        if sub_agent_name:
            sub_config = self._load_sub_agent_config(sub_agent_name)
            if sub_config and sub_config.scoped_context:
                self._tables_by_datasource = sub_config.scoped_context.tables_by_datasource
                self._explicit_subject_sources = sub_config.scoped_context.subjects_by_datasource is not None
        if self._tables_by_datasource is not None:
            self._require_scoped_datasource(self._default_datasource)
            self._datasources = [name for name in self._datasources if name in self._tables_by_datasource]
            if not self._explicit_subject_sources or self._tables_by_datasource[self._default_datasource]:
                self._scoped_patterns = self._patterns_for_connector(self._primary_connector)
        self._additional_scoped_patterns = (
            self._load_scoped_patterns(additional_scoped_tables) if additional_scoped_tables else []
        )
        if additional_scoped_tables and not self._additional_scoped_patterns:
            raise DatusException(
                ErrorCode.COMMON_VALIDATION_FAILED, message="The additional table scope has no valid patterns."
            )

        self._semantic_datasets = None
        if not initialize_metadata:
            self.schema_rag = None
            self.has_schema = False
            self.has_semantic_datasets = False
            return

        if storage_config and metadata_fts_enabled(storage_config):
            self.schema_rag = create_metadata_rag(storage_config, sub_agent_name)
        else:
            self.schema_rag = SchemaWithValueRAG(storage_config, sub_agent_name) if storage_config else None
        if agent_config and isinstance(getattr(agent_config, "project_name", ""), str):
            try:
                self._semantic_datasets = SemanticDatasetRAG(storage_config, sub_agent_name)
            except Exception as exc:
                logger.debug(f"Failed to initialize semantic dataset storage: {exc}")
        self.has_schema = self._has_schema_storage()

        try:
            self.has_semantic_datasets = self._semantic_datasets is not None and self._semantic_datasets.get_size() > 0
        except Exception:
            self._semantic_datasets = None
            self.has_semantic_datasets = False
        if not self.has_semantic_datasets and agent_config is not None:
            _warn_once_if_projection_is_stale(agent_config)

    # Capability consumed by trusted hosts before enabling model-free exports.
    MODEL_FREE_READS_VERSION = 1

    @property
    def policy_context(self) -> Dict[str, Any]:
        """Request-scoped policy inputs, read fresh from the config."""
        policy_context = getattr(self.agent_config, "policy_context", None)
        if policy_context is not None and not isinstance(policy_context, dict):
            raise DatusException(ErrorCode.TOOL_INVALID_INPUT, message="policy_context must be a JSON object")
        return dict(policy_context or {})

    @property
    def read_only(self) -> bool:
        """Whether this tool refuses non-read SQL. Resolved on every access.

        ORs the per-instance flag — set by read-only agents (Explore,
        ask_report/dashboard) and by the validator's shallow copy in
        ``datus.validation.llm_runner`` — with the deployment-wide
        ``AgentConfig.sql_read_only``. Tighten-only in both directions: neither
        source can relax the other.

        This is the effective posture, not the constructor argument, so that
        anything asking "is this tool read-only?" gets the answer the write
        paths will actually enforce. The MCP server's
        ``create_dynamic``/``create_static`` factories pass a config but no
        ``read_only`` flag, so on a hardened deployment their instances read
        ``True`` here despite nothing having passed it.

        Resolved per access rather than snapshotted in ``__init__`` for the same
        reason as ``principal`` above: the API hands nodes a per-request config
        clone, and a tool built before that clone was hardened must still honour
        it.

        ``coerce_bool`` rather than ``bool``: the ``getattr`` guard exists for
        duck-typed / host-supplied config objects, which are exactly the ones
        likely to carry a raw YAML value — and ``bool("false")`` is ``True``.
        """
        if self._read_only:
            return True
        return coerce_bool(getattr(self.agent_config, "sql_read_only", False), False)

    @read_only.setter
    def read_only(self, value: bool) -> None:
        # Tighten-only, matching ``AgentConfig.sql_read_only``: a caller may
        # harden an instance (``llm_runner`` does this to a shallow copy before
        # binding it to a hooks-free validator) but may not hand a write-capable
        # view of a read-only deployment to anything downstream.
        self._read_only = self._read_only or coerce_bool(value, False)

    def _refuse_write_if_read_only(
        self,
        operation: str,
        *,
        datasource: Optional[str] = "",
        sql_type: Optional[SQLType] = None,
        statement_kind: str = "",
        error: str = "",
    ) -> Optional[FuncToolResult]:
        """Gate every write entry point on the effective read-only posture.

        Returns ``None`` when the caller may proceed, or the ``FuncToolResult``
        to hand straight back when it may not. Defense-in-depth for read-only
        agents and read-only deployments alike: it is independent of
        ``PermissionHooks``, which several callers bypass entirely (validators
        run with ``hooks=None``, and the MCP server's tool instances never see
        hooks at all).

        Shared by all four write paths so a new one cannot be added with a
        subtly different rule, and so ``AgentConfig.sql_read_only`` means the
        same thing at each of them.

        Refusals are logged because a refusal is the event an operator actually
        wants to see: on a deployment running third-party-authored content it
        means that content just tried to write. Successful reads are already
        logged in ``read_query``, so staying silent here would record the benign
        path and drop the notable one. ``source`` separates a deployment-wide
        refusal from a read-only agent doing its job — the difference between
        "investigate this" and "working as intended".

        ``statement_kind`` is the finer-grained classification from
        ``parse_sql_statement_kind`` (``create`` / ``drop`` / ``alter`` /
        ``truncate``) when the caller has the SQL to derive it. It is preferred
        over ``sql_type`` in the log because ``ddl`` alone cannot tell an
        operator whether third-party content tried to create a table or drop
        one, and those warrant very different responses.
        """
        if self._uses_impersonation(datasource):
            return FuncToolResult(success=0, error=str(impersonation_refusal("only read-only operations are allowed")))
        if not self.read_only:
            return None
        logger.warning(
            f"{operation} rejected by read-only policy",
            sql_type=statement_kind or (sql_type.value if sql_type else ""),
            datasource=self._resolve_effective_datasource(datasource),
            sub_agent=self.sub_agent_name or "",
            source="agent" if self._read_only else "deployment",
        )
        return FuncToolResult(
            success=0,
            error=error or f"This agent is read-only: {operation} is not available.",
        )

    def _has_schema_storage(self) -> bool:
        if not self.schema_rag:
            return False
        get_schema_size = getattr(self.schema_rag, "get_schema_size", None)
        if callable(get_schema_size):
            try:
                return get_schema_size() > 0
            except Exception:
                return False
        schema_store = getattr(self.schema_rag, "schema_store", None)
        table_size = getattr(schema_store, "table_size", None)
        if callable(table_size):
            try:
                return table_size() > 0
            except Exception:
                return False
        return False

    @staticmethod
    def _metadata_search_rows(metadata: Any) -> List[Dict[str, Any]]:
        rows = metadata.to_pylist()
        result: List[Dict[str, Any]] = []
        metadata_fields = [*METADATA_TABLE_FIELDS, "identifier"]
        for row in rows:
            payload: Dict[str, Any] = {}
            payload_json = row.get("payload_json")
            if payload_json:
                try:
                    decoded = json.loads(payload_json)
                    if isinstance(decoded, dict):
                        description = decoded.get("description")
                        if description:
                            payload["description"] = description
                except (TypeError, ValueError):
                    pass
            for field in metadata_fields:
                if row.get(field) not in (None, ""):
                    payload[field] = row[field]
                else:
                    payload.setdefault(field, "")
            result.append(payload)
        return result

    @staticmethod
    def _qualified_table_name(row: Dict[str, Any]) -> str:
        qualified_name = ".".join(part for part in metadata_table_key(row)[:-1] if part)
        return qualified_name or str(row.get("identifier") or "")

    @staticmethod
    def _format_sample_rows(value: Any) -> list[Any]:
        if value in (None, "", [], {}):
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            return [value]
        text = str(value).strip()
        if not text:
            return []
        if text.startswith("[") or text.startswith("{"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return parsed
                if isinstance(parsed, dict):
                    return [parsed]
            except (TypeError, ValueError):
                pass
        try:
            rows = list(csv.DictReader(io.StringIO(text)))
            if rows:
                return rows
        except csv.Error:
            pass
        return [text]

    @classmethod
    def _sample_rows_by_table(
        cls, sample_values: Any, *, tables_only: bool = False
    ) -> Dict[tuple[str, ...], list[Any]]:
        if sample_values is None:
            return {}
        if getattr(sample_values, "num_rows", None) == 0:
            return {}
        selected_fields = [*METADATA_TABLE_FIELDS, "sample_rows"]
        columns = getattr(sample_values, "column_names", None)
        if columns is not None and not set(selected_fields).issubset(columns):
            return {}
        rows = sample_values.select(selected_fields).to_pylist()
        result: Dict[tuple[str, ...], list[Any]] = {}
        for row in rows:
            # metadata_table_key defaults a missing type to "table" for legacy rows.
            if not row.get("table_name") or (tables_only and row.get("table_type") != "table"):
                continue
            sample_rows = cls._format_sample_rows(row.get("sample_rows"))
            if sample_rows:
                result[metadata_table_key(row)] = sample_rows
        return result

    @classmethod
    def _search_table_result_row(
        cls,
        metadata_row: Dict[str, Any],
        sample_rows_by_table: Dict[tuple[str, ...], list[Any]],
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {"table_name": cls._qualified_table_name(metadata_row)}
        description = str(metadata_row.get("description") or "").strip()
        if description:
            result["description"] = description
        sample_rows = sample_rows_by_table.get(metadata_table_key(metadata_row))
        if sample_rows:
            result["sample_rows"] = sample_rows
        return result

    def close(self):
        """Return tool-owned borrows without closing a shared DBManager."""
        drain_connections(self)
        with getattr(self, "_connection_lock", threading.RLock()):
            leases = list(getattr(self, "_borrowed_connections", {}).values())
            self.__dict__.setdefault("_borrowed_connections", {}).clear()
            getattr(self, "_connector_cache", {}).clear()
            self._primary_connector = None
        for lease in leases:
            lease.release()

    def _init_single_db_connector(self, connector: BaseSqlConnector, datasource: str):
        # Legacy single connector mode
        self._db_manager = None
        self._default_datasource = datasource
        self._default_database = ""
        # Empty rather than absent: the attribute is read unconditionally when
        # deciding which tools to mount, so leaving it unset makes this mode
        # raise AttributeError instead of simply having no named datasources.
        self._datasources = []
        self._connector_cache = OrderedDict()
        self._connector_cache_size = 0
        self._primary_connector = connector
        self._is_multi_connector = False

    @property
    def connector(self) -> BaseSqlConnector:
        """Get the primary/default connector (for backward compatibility)."""
        return self._primary_connector

    @property
    def connector_datasource(self) -> Optional[str]:
        """Return the primary connector's registered source, if known."""
        return self._connector_datasources.get(id(self._primary_connector))

    def selected_database(self, datasource: str) -> str:
        """Return an explicit database binding only for the source that owns it."""
        if self._db_manager is None and (not self._default_datasource or datasource == self._default_datasource):
            return self._active_database_of(self._primary_connector)
        return self._default_database if datasource == self._default_datasource else ""

    @property
    def routable_datasources(self) -> tuple[str, ...]:
        """Named overrides this tool can route within its configured scope."""
        return tuple(self._datasources)

    @staticmethod
    def _config_skill_dialect(config: Any) -> str:
        raw_type = config.get("type") if isinstance(config, dict) else getattr(config, "type", None)
        return canonical_skill_dialect(raw_type)

    @property
    def bound_db_type(self) -> str:
        """Identify the bound adapter, independently of whether any secondary is routable."""
        if self._is_multi_connector:
            config = self.agent_config.current_db_configs().get(self._default_datasource)
            dialect = self._config_skill_dialect(config)
            if dialect:
                return dialect
        connector = self._primary_connector
        try:
            get_type = getattr(connector, "get_type", None)
            raw_type = get_type() if get_type is not None else getattr(connector, "dialect", None)
            return canonical_skill_dialect(raw_type)
        except Exception as exc:
            logger.debug("Failed to read bound database type: %s", exc)
            return ""

    @property
    def accessible_db_types(self) -> tuple[str, ...]:
        """Return the bound dialect followed by distinct, routable secondary dialects."""
        primary = self.bound_db_type
        dialects = (primary,) if primary else ()
        if not self._is_multi_connector:
            return dialects
        configs = self.agent_config.current_db_configs()
        secondary = {
            self._config_skill_dialect(configs.get(source))
            for source in self.routable_datasources
            if source != self._default_datasource
        }
        return (*dialects, *sorted(secondary - {"", primary}))

    @connection_scope
    def get_sql_generation_context(self, datasource: Optional[str] = None, database: str = "") -> Dict[str, Any]:
        """Resolve non-secret SQL hints from the same connector used by DB tools."""
        # A reminder naming the bound datasource is not a per-tool override:
        # retain its currently selected physical database (e.g. /database).
        target = None if datasource == self._default_datasource else datasource
        connector = self._get_connector(target, database)
        context = {}
        getter = getattr(connector, "get_sql_generation_context", None)
        if callable(getter):
            hints = getter(database_name=database or self._active_database_of(connector))
            if isinstance(hints, dict):
                context.update(hints)
        context["database"] = database or self._active_database_of(connector)
        return context

    @connection_scope
    def quote_sql_identifier(
        self,
        name: str,
        database: str = "",
        datasource: Optional[str] = "",
    ) -> str:
        """Quote one identifier with the connector selected for this request."""
        connector = self._get_connector(datasource, database)
        return connector.quote_identifier(name)

    def connector_for_execution_context(self, context):
        """Restore a persisted artifact query's binding independently of this turn."""
        from datus.schemas.database_context import DatabaseExecutionContext

        coordinates = DatabaseExecutionContext.from_mapping(context)
        if self._db_manager is not None:
            self._require_scoped_datasource(coordinates.datasource)

        if coordinates.database:
            dialect = (
                self._db_manager.datasource_dialect(coordinates.datasource)
                if self._db_manager is not None
                else self.connector.dialect
            )
            if dialect == "trino":
                # Older Trino adapters copied the schema into both saved coordinates.
                if coordinates.database != coordinates.schema:
                    raise ValueError("Invalid saved Trino context: database must match the saved schema")
                coordinates = replace(coordinates, database="")

        if self._db_manager is None:
            return self.connector
        connector = borrow_connector(self, coordinates.datasource, coordinates.database, context=coordinates)
        return self._track_connector(connector, coordinates.datasource)

    def connector_for_datasource_default(self, datasource: Optional[str] = None):
        """Replay legacy queries using configured defaults, independent of the turn."""
        if self._db_manager is None:
            return self.connector
        source = datasource or self._default_datasource
        self._require_scoped_datasource(source)
        return self._track_connector(borrow_connector(self, source, ""), source)

    def execution_context(self, connector, datasource: Optional[str] = "") -> Dict[str, str]:
        from datus.schemas.database_context import DatabaseExecutionContext

        return DatabaseExecutionContext.from_mapping(
            {
                "datasource": datasource or getattr(self, "_default_datasource", ""),
                "catalog": getattr(connector, "catalog_name", ""),
                "database": self._active_database_of(connector),
                "schema": getattr(connector, "schema_name", ""),
            }
        ).to_dict(include_empty=True)

    def _resolve_connector(self, datasource: str, database: str):
        """Bind native and pooled connections without mutating a shared connection."""
        context = getattr(self, "_execution_context", {})
        if context.get("datasource") == datasource and context.get("database", "") == database:
            from datus.schemas.database_context import DatabaseExecutionContext

            connector = borrow_connector(
                self, datasource, database, context=DatabaseExecutionContext.from_mapping(context)
            )
        else:
            connector = borrow_connector(self, datasource, database)
        return self._track_connector(connector, datasource)

    def _require_scoped_datasource(self, datasource: str) -> None:
        """Reject sources absent from an explicitly configured grouped scope."""
        scopes = getattr(self, "_tables_by_datasource", None)
        if scopes is not None and datasource not in scopes:
            raise DatusException(
                ErrorCode.COMMON_VALIDATION_FAILED,
                message=f"Datasource '{datasource}' is outside the scoped context.",
            )

    def _track_connector(self, connector: BaseSqlConnector, datasource: str) -> BaseSqlConnector:
        """Remember the source that owns a connector for dialect-specific scope checks."""
        if not hasattr(self, "_connector_datasources"):
            self._connector_datasources = {}
        self._connector_datasources[id(connector)] = datasource
        return connector

    def _patterns_for_connector(self, connector: Optional[BaseSqlConnector] = None) -> List[ScopedTablePattern]:
        """Resolve table patterns for the routed source, rejecting empty grouped scopes."""
        scopes = getattr(self, "_tables_by_datasource", None)
        if scopes is None:
            return self._scoped_patterns
        connector = connector or self._primary_connector
        source = self._connector_datasources.get(id(connector))
        if source is None:
            raise DatusException(ErrorCode.COMMON_VALIDATION_FAILED, message="Unbound connector in scoped context.")
        self._require_scoped_datasource(source)
        if not hasattr(self, "_datasource_pattern_cache"):
            self._datasource_pattern_cache = {}
        key = (source, connector.dialect, scopes[source])
        if key not in self._datasource_pattern_cache:
            patterns = [
                pattern
                for token in scopes[source].replace("\n", ",").split(",")
                if (pattern := self._parse_scope_token(token, connector)) is not None
            ]
            if not patterns:
                raise DatusException(
                    ErrorCode.COMMON_VALIDATION_FAILED,
                    message=f"Datasource '{source}' has no valid table scope; use '*' to explicitly allow all tables.",
                )
            self._datasource_pattern_cache[key] = patterns
        return self._datasource_pattern_cache[key]

    @mcp_step("db.resolve_connector")
    def _get_connector(
        self, datasource: Optional[str] = None, database: str = "", *, defer_query_connect: bool = False
    ) -> BaseSqlConnector:
        """
        Get connector for the specified (datasource, database).

        In single connector mode, always returns the primary connector.
        In multi-connector mode, returns cached connector or fetches from db_manager.

        Args:
            datasource: Datasource name. If None/empty, uses default datasource.
            database: Physical database within the datasource. Routes the connector to it
                (required for multi-database datasources, e.g. a sqlite/duckdb glob). If empty,
                uses this tool's default database (unless a per-call datasource override is given).

        Returns:
            BaseSqlConnector for the specified (datasource, database)
        """
        if self._db_manager is None:
            # Single connector mode
            return self._primary_connector

        # Multi-connector mode: route by (datasource, database). DBManager.get_conn binds
        # the connector to the database (selects the file for a glob datasource).
        ds = datasource or self._default_datasource
        self._require_scoped_datasource(ds)
        if self._uses_impersonation(ds):
            self._resolve_impersonation(ds)
        scopes = getattr(self, "_tables_by_datasource", None)
        if getattr(self, "_explicit_subject_sources", False) and scopes is not None and not scopes[ds]:
            raise DatusException(
                ErrorCode.COMMON_VALIDATION_FAILED, message=f"No tables are selected in datasource '{ds}'."
            )
        db = database or (self._default_database if ds == self._default_datasource else "")
        key = (ds, db)

        # Managed lookups must re-borrow: an idle connector may have been evicted
        # by its owner even though the tool's lookup entry is still present.
        cache_lock = getattr(self, "_connection_lock", threading.RLock())
        with cache_lock:
            if key in self._connector_cache and not callable(getattr(type(self._db_manager), "acquire_conn", None)):
                self._connector_cache.move_to_end(key)
                return self._connector_cache[key]

        try:
            connector = self._resolve_connector(ds, db)
        except DatusException:
            # Preserve database-level routing errors (e.g. invalid database name with the
            # list of available databases) so ``/database`` failures stay diagnosable.
            raise
        except (KeyError, ValueError) as e:
            raise DatusException(
                ErrorCode.COMMON_VALIDATION_FAILED,
                message=f"Datasource '{ds}' is not configured. Available datasources: {', '.join(self._datasources)}.",
            ) from e

        # Deadline-aware reads open the connection under their budgeted lock.
        defer_connect = (
            defer_query_connect
            and _sql_tool_state.get() is not None
            and getattr(connector, "supports_read_query_timeout", False) is True
        )
        if not defer_connect and not self._uses_impersonation(ds) and hasattr(connector, "connect"):
            connector.connect()

        # Add to cache with LRU eviction
        with cache_lock:
            if (
                key not in self._connector_cache
                and self._connector_cache_size > 0
                and len(self._connector_cache) >= self._connector_cache_size
            ):
                evicted_name, _ = self._connector_cache.popitem(last=False)
                logger.debug(f"LRU evicting connector: {evicted_name}")
            self._connector_cache[key] = connector
            self._connector_cache.move_to_end(key)
        return connector

    def _reset_database_for_rag(self, datasource: Optional[str] = "") -> str:
        connector = self._get_connector(datasource)
        return connector.database_name

    @staticmethod
    def _active_database_of(connector: Any) -> str:
        """Return the connector's active physical database as a plain string.

        Some test fixtures use ``MagicMock`` connectors — attribute access
        returns a ``Mock`` instance that is truthy, so a naive
        ``getattr(c, "database_name", "") or ""`` leaks a Mock into the
        ``TableTarget.database`` slot. Production connectors expose this as
        a ``str``; this helper enforces that contract.
        """
        val = getattr(connector, "database_name", None)
        return val if isinstance(val, str) else ""

    def _determine_field_order(self, connector: Optional[BaseSqlConnector] = None) -> Sequence[str]:
        """Return namespace fields supported by the selected connector dialect."""
        connector = connector or self._primary_connector
        dialect = getattr(connector, "dialect", "") or ""
        capabilities = get_effective_capabilities(connector, dialect)
        fields: List[str] = []
        if "catalog" in capabilities:
            fields.append("catalog")
        if "database" in capabilities or dialect == DBType.SQLITE:
            fields.append("database")
        if "schema" in capabilities:
            fields.append("schema")
        fields.append("table")
        return fields

    def _load_scoped_patterns(self, explicit_tokens: Optional[Iterable[str]]) -> List[ScopedTablePattern]:
        tokens: List[str] = []
        if explicit_tokens:
            tokens.extend(explicit_tokens)
        else:
            tokens.extend(self._resolve_scoped_context_tables())

        patterns: List[ScopedTablePattern] = []
        for token in tokens:
            scoped_pattern = self._parse_scope_token(token)
            if scoped_pattern:
                patterns.append(scoped_pattern)
        return patterns

    def _resolve_scoped_context_tables(self) -> Sequence[str]:
        if not self.agent_config:
            return []
        scoped_entries: List[str] = []

        if self.sub_agent_name:
            sub_agent_config = self._load_sub_agent_config(self.sub_agent_name)
            if sub_agent_config and sub_agent_config.scoped_context and sub_agent_config.scoped_context.tables:
                scoped_entries.extend(sub_agent_config.scoped_context.as_lists().tables)

        return scoped_entries

    def _load_sub_agent_config(self, sub_agent_name: str) -> Optional[SubAgentConfig]:
        """Load validated sub-agent configuration without silently discarding malformed grouped scopes."""
        if not self.agent_config:
            return None
        try:
            config = self.agent_config.sub_agent_config(sub_agent_name)
        except Exception:
            return None

        if not config:
            return None
        if isinstance(config, SubAgentConfig):
            return config

        try:
            return SubAgentConfig.model_validate(config)
        except Exception as exc:
            raw_scope = config.get("scoped_context") if isinstance(config, dict) else None
            if isinstance(raw_scope, dict) and "tables_by_datasource" in raw_scope:
                raise DatusException(
                    ErrorCode.COMMON_VALIDATION_FAILED,
                    message="Malformed datasource table scopes; refusing unscoped database access.",
                ) from exc
            return None

    def _parse_scope_token(
        self, token: str, connector: Optional[BaseSqlConnector] = None
    ) -> Optional[ScopedTablePattern]:
        """Parse one table-scope token using the selected connector dialect."""
        token = (token or "").strip()
        if not token:
            return None
        dialect = getattr(connector or self._primary_connector, "dialect", "") or ""
        parsed = parse_table_name_parts(token, dialect)
        if not parsed.get("table_name"):
            return None
        values = {
            "catalog": parsed.get("catalog_name", ""),
            "database": parsed.get("database_name", ""),
            "schema": parsed.get("schema_name", ""),
            "table": parsed.get("table_name", ""),
        }
        return ScopedTablePattern(raw=token, **values)

    def _list_table_semantic_datasets(
        self,
        catalog: str = "",
        database: str = "",
        schema: str = "",
        table_name: str = "",
        semantic_model: str = "",
    ) -> List[Dict[str, Any]]:
        """Every semantic dataset bound to one physical table, primary first."""
        if self._semantic_datasets is None:
            return []
        rows = self._semantic_datasets.list_datasets(
            catalog_name=catalog,
            database_name=database,
            schema_name=schema,
            table_name=table_name,
            semantic_model=semantic_model,
            select_fields=[
                "semantic_model_name",
                "dataset_name",
                "description",
                "yaml_path",
            ],
        )
        logger.debug(f"list_table_semantic_datasets for {table_name!r}: {len(rows)} dataset(s)")
        return rows

    def _table_semantic_model_names(self, coordinate: "TableCoordinate") -> List[str]:
        """Names of every semantic model describing one table, in lookup order."""
        rows = self._list_table_semantic_datasets(
            coordinate.catalog, coordinate.database, coordinate.schema, coordinate.table
        )
        return [str(row.get("semantic_model_name") or "") for row in rows if row.get("semantic_model_name")]

    def _get_table_semantic_projection(
        self,
        catalog: str = "",
        database: str = "",
        schema: str = "",
        table_name: str = "",
        semantic_model: str = "",
    ) -> Dict[str, Any]:
        """The primary dataset for one table, with its fields and relationships."""
        if self._semantic_datasets is None:
            return {}
        projection = self._semantic_datasets.get_table_projection(
            catalog_name=catalog,
            database_name=database,
            schema_name=schema,
            table_name=table_name,
            semantic_model=semantic_model,
        )
        return projection or {}

    def _semantic_description_for_row(self, metadata_row: Dict[str, Any]) -> str:
        """Business description for one search hit, or "" when it has none.

        Reads the primary semantic dataset, so search_table and describe_table
        agree on which model speaks for a table. A table modelled by several
        semantic models is legitimate, so this lookup must never fail the
        search — it only ever contributes a description.
        """
        try:
            datasets = self._list_table_semantic_datasets(
                metadata_row.get("catalog_name", ""),
                metadata_row.get("database_name", ""),
                metadata_row.get("schema_name", ""),
                metadata_row.get("table_name", ""),
            )
        except Exception as e:
            logger.warning(f"Failed to read semantic datasets for {metadata_row.get('table_name')!r}: {e}")
            return ""
        return str(datasets[0].get("description") or "") if datasets else ""

    @staticmethod
    def _decode_profile_json(value: Any, default: Any) -> Any:
        if value in (None, ""):
            return default
        if isinstance(value, (dict, list)):
            return value
        if not isinstance(value, str):
            return default
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _semantic_field_role(field: Dict[str, Any]) -> str:
        """Name the role a field plays, from the flags stored on its row."""
        if field.get("is_primary_key"):
            return "primary_key"
        if field.get("is_time"):
            return "time_dimension"
        if field.get("is_dimension"):
            return "dimension"
        return "field"

    def _apply_table_semantic_profile(self, result_data: Dict[str, Any], projection: Dict[str, Any]) -> None:
        """Attach one semantic dataset to describe_table output.

        Descriptions, column enrichment and relationships all come from the
        primary dataset alone. OSI relationships reference dataset names, which
        are local to their semantic model, so merging two models would assert a
        join graph that exists in neither. Any further datasets are surfaced as
        navigation under ``table.alternatives`` instead, and the caller can pull
        one up in full by passing ``semantic_model``.
        """

        columns = result_data.get("columns", [])
        semantic_fields = projection.get("fields") or []
        alternatives = projection.get("alternatives") or []
        ai_context = self._decode_profile_json(projection.get("ai_context_json"), None)

        table = {
            "name": (
                projection.get("dataset_name") or projection.get("semantic_model_name") or projection.get("name") or ""
            ),
            "description": projection.get("description", ""),
        }
        if ai_context not in (None, "", [], {}):
            table["ai_context"] = ai_context
        if alternatives:
            table["semantic_model"] = projection.get("semantic_model_name", "")
            table["alternatives"] = [
                {
                    "semantic_model": alternative.get("semantic_model_name", ""),
                    "dataset": alternative.get("dataset_name", ""),
                    "description": alternative.get("description", ""),
                    "yaml_path": alternative.get("yaml_path", ""),
                }
                for alternative in alternatives
            ]
        result_data["table"] = table
        result_data["semantic"] = {
            "relationships": [
                {
                    key: value
                    for key, value in {
                        "name": relationship.get("name", ""),
                        "type": relationship.get("rel_type", ""),
                        "join_type": relationship.get("join_type", ""),
                        "from_dataset": relationship.get("from_dataset", ""),
                        "to_dataset": relationship.get("to_dataset", ""),
                        "from_columns": self._decode_profile_json(relationship.get("from_columns_json"), []),
                        "to_columns": self._decode_profile_json(relationship.get("to_columns_json"), []),
                        "ai_context": self._decode_profile_json(relationship.get("ai_context_json"), None),
                    }.items()
                    if value not in (None, "", [], {})
                }
                for relationship in projection.get("relationships") or []
            ],
        }

        semantic_lookup: Dict[str, Dict[str, Any]] = {}
        for field in semantic_fields:
            if not isinstance(field, dict):
                continue
            for key in ("expr", "name"):
                value = field.get(key)
                if value:
                    semantic_lookup.setdefault(str(value).strip("`").lower(), field)

        for col in columns:
            col_name = str(col.get("name", "")).lower()
            field = semantic_lookup.get(col_name)
            if not field:
                continue
            description = field.get("description") or ""
            field_ai_context = self._decode_profile_json(field.get("ai_context_json"), None)
            col["semantic_role"] = self._semantic_field_role(field)
            col["is_dimension"] = bool(field.get("is_dimension"))
            if field_ai_context not in (None, "", [], {}):
                col["ai_context"] = field_ai_context
            if description:
                col["semantic_description"] = description
                col["comment"] = description

    def _enrich_fields_with_descriptions(
        self, field_list_json: str, ddl_columns: List[Dict[str, Any]], field_type: str
    ) -> List[Dict[str, Any]]:
        """
        Enrich field list with descriptions from YAML (priority) and DDL (fallback).

        Args:
            field_list_json: JSON string of field definitions from semantic model
            ddl_columns: Column metadata from DDL
            field_type: Type of fields ("dimensions", "measures", "identifiers")

        Returns:
            List of enriched field dictionaries with name and description
        """
        import json

        try:
            # Parse field list from JSON string
            if not field_list_json:
                return []

            field_list = json.loads(field_list_json) if isinstance(field_list_json, str) else field_list_json

            # Handle simple list of field names
            if isinstance(field_list, list) and all(isinstance(f, str) for f in field_list):
                field_list = [{"name": f} for f in field_list]
            elif not isinstance(field_list, list):
                return []

            # Build DDL column lookup by name
            ddl_lookup = {col.get("name", "").lower(): col for col in ddl_columns if "name" in col}

            # Enrich each field
            enriched_fields = []
            for field in field_list:
                if isinstance(field, str):
                    field = {"name": field}
                elif not isinstance(field, dict):
                    continue

                field_name = field.get("name", "")
                if not field_name:
                    continue

                enriched_field = {"name": field_name}

                # Priority 1: Use description from YAML if exists
                if "description" in field and field["description"]:
                    enriched_field["description"] = field["description"]
                else:
                    # Priority 2: Fallback to DDL column comment
                    ddl_col = ddl_lookup.get(field_name.lower())
                    if ddl_col and ddl_col.get("comment"):
                        enriched_field["description"] = ddl_col["comment"]

                # Preserve other field attributes (type, expr, entity, etc.)
                for key, value in field.items():
                    if key not in ("name", "description"):
                        enriched_field[key] = value

                enriched_fields.append(enriched_field)

            return enriched_fields

        except Exception as e:
            logger.warning(f"Failed to enrich {field_type} with descriptions: {e}")
            return []

    def _resolve_workspace_root(self) -> str:
        """Resolve workspace_root from ``agent_config.project_root``; fall back to cwd."""
        if self.agent_config and hasattr(self.agent_config, "project_root"):
            workspace_root = self.agent_config.project_root
        else:
            workspace_root = "."
        return os.path.expanduser(workspace_root)

    def _read_sql_from_file(self, file_path: str) -> str:
        """Read SQL content from a file path relative to workspace root.

        Delegates the path-safety checks and read to the shared
        :func:`read_workspace_sql_file` so the execution path and the
        permission gate resolve a ``.sql`` reference identically.
        """
        from datus.utils.sql_utils import read_workspace_sql_file

        workspace_root = self._resolve_workspace_root()
        path_allowed = getattr(self, "sql_file_allowed", None)
        try:
            if path_allowed is not None:
                return read_workspace_sql_file(file_path, workspace_root, path_allowed=path_allowed)
            return read_workspace_sql_file(file_path, workspace_root)
        except FileNotFoundError:
            raise DatusException(
                ErrorCode.COMMON_FILE_NOT_FOUND,
                message_args={"config_name": "SQL", "file_name": file_path},
            )
        except ValueError as e:
            raise DatusException(
                ErrorCode.TOOL_INVALID_INPUT,
                message_args={"error_message": str(e)},
            )

    @staticmethod
    def _normalize_identifier_part(value: Optional[str]) -> str:
        if value is None:
            return ""
        normalized = str(value).strip()
        if not normalized:
            return ""
        # Strip common quoting characters
        return normalized.strip("`\"'[]")

    def _default_field_value(
        self,
        field: str,
        explicit: Optional[str],
        connector: Optional[BaseSqlConnector] = None,
    ) -> str:
        """Resolve a namespace field from explicit input or supported connector defaults."""
        if field not in (self._determine_field_order(connector) if connector is not None else self._field_order):
            return ""
        if explicit:
            return self._normalize_identifier_part(explicit)

        fallback_attr_map = {
            "catalog": "catalog_name",
            "database": "database_name",
            "schema": "schema_name",
        }
        fallback_attr = fallback_attr_map.get(field)
        source_connector = connector or self.connector
        if fallback_attr and hasattr(source_connector, fallback_attr):
            return self._normalize_identifier_part(getattr(source_connector, fallback_attr))
        return ""

    def _dialect_for_datasource(self, datasource: Optional[str] = "") -> str:
        try:
            connector = self._get_connector(datasource)
        except Exception:
            connector = self.connector
        return getattr(connector, "dialect", "") or ""

    def _normalize_namespace_args(
        self,
        catalog: Optional[str] = "",
        database: Optional[str] = "",
        schema: Optional[str] = "",
        datasource: Optional[str] = "",
    ) -> tuple[str, str, str]:
        catalog_value = self._normalize_identifier_part(catalog)
        database_value = self._normalize_identifier_part(database)
        schema_value = self._normalize_identifier_part(schema)

        try:
            connector = self._get_connector(datasource)
        except Exception:
            connector = self.connector
        dialect = getattr(connector, "dialect", "") or ""
        if not supports_namespace("catalog", connector=connector, dialect=dialect):
            if (
                catalog_value
                and not database_value
                and supports_namespace("database", connector=connector, dialect=dialect)
            ):
                database_value = catalog_value
            catalog_value = ""

        return catalog_value, database_value, schema_value

    def _build_table_coordinate(
        self,
        raw_name: str,
        catalog: Optional[str] = "",
        database: Optional[str] = "",
        schema: Optional[str] = "",
        connector: Optional[BaseSqlConnector] = None,
    ) -> TableCoordinate:
        routed_connector = connector or self.connector
        coordinate = TableCoordinate(
            catalog=self._default_field_value("catalog", catalog, routed_connector),
            database=self._default_field_value("database", database, routed_connector),
            schema=self._default_field_value("schema", schema, routed_connector),
            table=self._normalize_identifier_part(raw_name),
        )
        dialect = getattr(routed_connector, "dialect", "") or ""
        parsed = parse_table_name_parts(raw_name, dialect)
        for field, parsed_field in (
            ("catalog", "catalog_name"),
            ("database", "database_name"),
            ("schema", "schema_name"),
            ("table", "table_name"),
        ):
            if parsed.get(parsed_field):
                setattr(coordinate, field, self._normalize_identifier_part(parsed[parsed_field]))
        return coordinate

    @contextmanager
    def _metadata_access(
        self, datasource: Optional[str], connector: BaseSqlConnector
    ) -> Iterator["MetadataFilter | None"]:
        from datus.tools.policy_runtime import PolicyRuntime

        runtime = PolicyRuntime(self.agent_config)
        source = self._resolve_policy_datasource(datasource, connector=connector)
        identity = self._resolve_impersonation(datasource, connector)
        with adapter_impersonation_scope(connector, identity, sql_policy="sql-policy" in runtime.runtime_names):
            yield runtime.bind_metadata_filter(
                connector=connector, datasource=source, policy_context=self.policy_context
            )

    @staticmethod
    def _listing_candidate(
        name: str, catalog: str, database: str, schema: str, connector: BaseSqlConnector, levels: Sequence[str]
    ) -> dict[str, str]:
        dialect = connector.dialect
        if dialect == DBType.SQLITE and isinstance(connector.config, SQLiteConfig):
            # sqlite_master always returns literal names in main, even for a routed file.
            return vars(TableCoordinate(database="main", table=name))
        if dialect == "trino":
            schema, database = schema or database, ""

        # Most adapters join only the unpinned levels. Never right-align a
        # display prefix over a caller-supplied coordinate.
        candidate = vars(TableCoordinate(catalog=catalog, database=database, schema=schema, table=name))
        missing = [field for field in levels if not candidate[field]]
        repeats_levels = dialect == "databricks" or (dialect == "mssql" and bool(missing))
        if repeats_levels:
            # These adapters can repeat pinned levels and escape dotted components.
            parsed = parse_table_name_parts(name, dialect)
            parts = [
                parsed[field]
                for field in ("catalog_name", "database_name", "schema_name", "table_name")
                if parsed[field]
            ]
        elif missing:
            parts = name.split(".")
        else:
            return candidate
        if not parts or len(parts) > len(levels) + 1:
            return vars(TableCoordinate())
        candidate["table"] = parts.pop()
        if not parts:
            return candidate
        if len(parts) == len(levels) and repeats_levels:
            missing = levels
        if len(parts) > len(missing):
            return vars(TableCoordinate())
        # StarRocks and Doris omit the catalog even for an unscoped listing.
        for field, value in zip(missing[-len(parts) :], parts):
            if candidate[field] and candidate[field] != value:
                return vars(TableCoordinate())
            candidate[field] = value
        return candidate

    @staticmethod
    def _cached_candidate(row: dict, connector: BaseSqlConnector) -> dict[str, str | None]:
        # Storage identifiers are display keys, not SQL references.
        database = row.get("database_name")
        if connector.dialect == DBType.SQLITE and database and database == connector.database_name:
            database = "main"
        return {
            "catalog": row.get("catalog_name"),
            "database": database,
            "schema": row.get("schema_name"),
            "table": row.get("table_name"),
        }

    @contextmanager
    def _metadata_inspection(
        self, datasource: Optional[str], connector: BaseSqlConnector, coordinate: TableCoordinate
    ) -> Iterator["MetadataFilter | None"]:
        with self._metadata_access(datasource, connector) as policy:
            if policy:
                parts = [coordinate.catalog, coordinate.database, coordinate.schema, coordinate.table]
                if connector.dialect == DBType.SQLITE and isinstance(connector.config, SQLiteConfig):
                    # Authorize the requested attachment and the actual SQLite adapter
                    # targets (unqualified PRAGMA and main.sqlite_master).
                    if coordinate.database and coordinate.database not in ("main", connector.database_name):
                        policy.check_inspection(".".join(connector.quote_identifier(p) for p in parts if p))
                    policy.check_inspection(connector.quote_identifier(coordinate.table))
                    parts = ["main", coordinate.table]
                policy.check_inspection(".".join(connector.quote_identifier(part) for part in parts if part))
            yield policy

    def _check_ddl_result(
        self, policy: "MetadataFilter", connector: BaseSqlConnector, coordinate: TableCoordinate, rows: list[dict]
    ) -> None:
        """A DDL lookup can fan out across attached databases even for a single name."""
        denial = "Object inspection is unavailable"
        if len(rows) != 1:
            raise DatusException(ErrorCode.POLICY_DENIED, message=denial)
        fields = self._determine_field_order(connector)
        expected = vars(coordinate)
        actual = self._cached_candidate(rows[0], connector)
        if len(fields) == 1:
            fields = [key for key in expected if expected[key] or actual[key]]
        if (
            connector.dialect == DBType.SQLITE
            and isinstance(connector.config, SQLiteConfig)
            and coordinate.database in ("", connector.database_name)
        ):
            expected = {**expected, "database": "main"}
        if not all(actual[field] for field in fields):
            raise DatusException(ErrorCode.POLICY_DENIED, message=denial)
        if not all(expected[field] for field in fields):
            # A partial name can resolve through a search path. Compare both
            # identities in the provider's namespace and identifier case rules.
            requested = ".".join(connector.quote_identifier(expected[field]) for field in fields if expected[field])
            returned = ".".join(connector.quote_identifier(actual[field]) for field in fields)
            expected = policy.resolve_object(requested)
            actual = policy.resolve_object(returned)
        if any(not actual.get(field) or actual[field] != expected.get(field) for field in fields):
            raise DatusException(ErrorCode.POLICY_DENIED, message=denial)

    def _table_scope_groups(self, connector: Optional[BaseSqlConnector]) -> tuple[List[ScopedTablePattern], ...]:
        return self._patterns_for_connector(connector), getattr(self, "_additional_scoped_patterns", [])

    def _table_matches_scope(self, coordinate: TableCoordinate, connector: Optional[BaseSqlConnector] = None) -> bool:
        """Check a table coordinate against the selected connector's table scope."""
        return all(
            not patterns or any(pattern.matches(coordinate) for pattern in patterns)
            for patterns in self._table_scope_groups(connector)
        )

    def _filter_table_entries(
        self,
        entries: Sequence[Dict[str, Any]],
        catalog: Optional[str],
        database: Optional[str],
        schema: Optional[str],
        connector: BaseSqlConnector,
    ) -> List[Dict[str, Any]]:
        """Keep metadata entries permitted by the routed connector's table scope."""
        if not any(self._table_scope_groups(connector)):
            return list(entries)

        filtered: List[Dict[str, Any]] = []
        for entry in entries:
            coordinate = self._build_table_coordinate(
                raw_name=str(entry.get("qualified_name", "")),
                catalog=catalog,
                database=database,
                schema=schema,
                connector=connector,
            )
            if self._table_matches_scope(coordinate, connector):
                filtered.append(entry)
        return filtered

    def _matches_catalog_database(self, pattern: ScopedTablePattern, catalog: str, database: str) -> bool:
        if pattern.catalog and not _pattern_matches(pattern.catalog, catalog):
            return False
        if pattern.database and not _pattern_matches(pattern.database, database):
            return False
        return True

    def _database_matches_scope(
        self, catalog: Optional[str], database: str, connector: Optional[BaseSqlConnector] = None
    ) -> bool:
        """Check database visibility against the selected connector's table scope."""
        patterns = self._patterns_for_connector(connector)
        if not patterns:
            return True
        catalog_value = self._default_field_value("catalog", catalog or "", connector)
        database_value = self._default_field_value("database", database or "", connector)

        wildcard_allowed = False
        for pattern in patterns:
            if not self._matches_catalog_database(pattern, catalog_value, database_value):
                continue
            if pattern.database:
                if _pattern_matches(pattern.database, database_value):
                    return True
                continue
            wildcard_allowed = True
        return wildcard_allowed

    def _schema_matches_scope(
        self,
        catalog: Optional[str],
        database: Optional[str],
        schema: str,
        connector: Optional[BaseSqlConnector] = None,
    ) -> bool:
        """Check schema visibility against the selected connector's table scope."""
        patterns = self._patterns_for_connector(connector)
        if not patterns:
            return True
        catalog_value = self._default_field_value("catalog", catalog or "", connector)
        database_value = self._default_field_value("database", database or "", connector)
        schema_value = self._default_field_value("schema", schema or "", connector)

        wildcard_allowed = False
        for pattern in patterns:
            if not self._matches_catalog_database(pattern, catalog_value, database_value):
                continue
            if pattern.schema:
                if _pattern_matches(pattern.schema, schema_value):
                    return True
                continue
            wildcard_allowed = True
        return wildcard_allowed

    def _check_sql_table_scope(self, sql: str, connector: Optional[BaseSqlConnector] = None) -> List[str]:
        """Return table names from *sql* that fall outside the scoped context."""
        routed_connector = connector or self._primary_connector
        scope_groups = self._table_scope_groups(routed_connector)
        if not any(scope_groups):
            return []
        from datus.utils.sql_utils import extract_table_names_for_scope, table_name_field_order

        dialect = getattr(routed_connector, "dialect", "") or ""
        out_of_scope: List[str] = []
        for target in extract_table_names_for_scope(sql, dialect=dialect):
            if isinstance(target, tuple):
                # Metadata tokens are already decoded. A dot inside one token is literal.
                fields = table_name_field_order(dialect)
                if len(target) > len(fields):
                    raise ValueError("Too many SQL qualifiers for this dialect. Use list_tables or describe_table.")
                parts = dict(zip(fields[-len(target) :], target))
                coordinate = TableCoordinate(
                    **{
                        field: parts.get(f"{field}_name") or self._default_field_value(field, "", routed_connector)
                        for field in ("catalog", "database", "schema")
                    },
                    table=parts["table_name"],
                )
                name = ".".join(target)
            else:
                name = target
                coordinate = self._build_table_coordinate(raw_name=name, connector=routed_connector)

            unresolved = [field for field in ("catalog", "database", "schema") if not getattr(coordinate, field)]
            for patterns in scope_groups:
                candidates = [pattern for pattern in patterns if pattern.matches(coordinate)]
                if candidates and not any(
                    all(getattr(pattern, field) in ("", "*", "%") for field in unresolved) for pattern in candidates
                ):
                    field = next(
                        field
                        for field in unresolved
                        if any(getattr(pattern, field) not in ("", "*", "%") for pattern in candidates)
                    )
                    raise ValueError(
                        f"Unresolved {field} in SQL scope analysis; qualify the table or configure context"
                    )
            if not self._table_matches_scope(coordinate, routed_connector):
                out_of_scope.append(name)
        return out_of_scope

    # Public methods that belong to the tool-plumbing framework rather than the
    # agent-facing tool surface. ``to_function_tool`` converts a bound method into
    # a Tool; ``available_tools`` assembles the runtime list. Neither is a tool
    # itself. Mirrors ``FilesystemFuncTool._BASE_TOOL_FRAMEWORK_METHODS``.
    _FRAMEWORK_METHODS: frozenset = frozenset(
        {"available_tools", "to_function_tool", "get_sql_generation_context", "close"}
    )

    # Internal statement-dispatch targets of the unified ``execute_sql`` entry
    # point. ``execute_sql`` detects the statement type and routes to these by
    # hand (SELECT -> read_query, DML -> execute_write, DDL/other -> execute_ddl),
    # so they are never @mcp_tool()-decorated and never mounted as tools. They
    # stay public because callers across modules (semantic_discovery_tools,
    # reference_template_tools) and the connectors share the vocabulary, but they
    # must not leak into the agent tool surface (VALID_TOOL_METHODS / the saas
    # editor catalog) or the permission registry.
    _INTERNAL_SQL_METHODS: frozenset = frozenset(
        {
            "read_query",
            "execute_read_enforced",
            "guard_estimated_rows",
            "execute_write",
            "execute_ddl",
            "get_table_ddl",
            "quote_sql_identifier",
            "connector_for_execution_context",
            "connector_for_datasource_default",
            "execution_context",
            "selected_database",
        }
    )

    @staticmethod
    def all_tools_name() -> List[str]:
        # Agent-facing tool surface: every public tool method, including the ones
        # gen_job mounts directly (``transfer_query_result``, migration wrappers)
        # that never carry an @mcp_tool() decorator. Framework plumbing and the
        # internal execute_sql dispatch helpers are filtered out. Feeds both
        # VALID_TOOL_METHODS and the permission registry
        # (AgenticNode._populate_tool_registry).
        from datus.utils.class_utils import get_public_instance_methods

        excluded = DBFuncTool._FRAMEWORK_METHODS | DBFuncTool._INTERNAL_SQL_METHODS
        return [name for name in get_public_instance_methods(DBFuncTool).keys() if name not in excluded]

    @staticmethod
    def _dialect_name(value: Any) -> str:
        raw_value = getattr(value, "value", value)
        if not isinstance(raw_value, str):
            return ""
        return raw_value.strip().lower()

    def _configured_tool_dialects(self) -> set[str]:
        dialects: set[str] = set()
        if self._is_multi_connector and self.agent_config:
            try:
                db_configs = self.agent_config.current_db_configs()
            except Exception:
                db_configs = {}
            if isinstance(db_configs, dict):
                for db_config in db_configs.values():
                    if isinstance(db_config, dict):
                        dialect = db_config.get("type", "")
                    else:
                        dialect = getattr(db_config, "type", "")
                    normalized = self._dialect_name(dialect)
                    if normalized:
                        dialects.add(normalized)

        if not dialects:
            normalized = self._dialect_name(getattr(self.connector, "dialect", ""))
            if normalized:
                dialects.add(normalized)
        return dialects

    def _configured_supports(self, namespace: str) -> bool:
        primary_dialect = self._dialect_name(getattr(self.connector, "dialect", ""))
        if namespace in get_effective_capabilities(self.connector, primary_dialect):
            return True
        return any(
            namespace in get_effective_capabilities(dialect=dialect)
            for dialect in self._configured_tool_dialects()
            if dialect != primary_dialect
        )

    def _excluded_tool_params(self) -> set[str]:
        excluded: set[str] = set()
        if not self._configured_supports("catalog"):
            excluded.add("catalog")
        return excluded

    def _supports_sql_tool_timeout(self) -> bool:
        if getattr(self.connector, "supports_query_timeout_override", False) is True:
            return True
        if not self._is_multi_connector or not self.agent_config:
            return False

        try:
            configs = self.agent_config.current_db_configs()
        except Exception:
            return False
        if not isinstance(configs, dict):
            return False

        for datasource in self._datasources:
            if datasource == self._default_datasource:
                continue
            config = configs.get(datasource)
            if config is None:
                continue
            raw_type = config.get("type", "") if isinstance(config, dict) else getattr(config, "type", "")
            metadata = connector_registry.get_metadata(self._dialect_name(raw_type))
            if metadata is None:
                continue
            capability = getattr(metadata.connector_class, "supports_query_timeout_override", False)
            if capability is True:
                return True
            if not isinstance(capability, property):
                continue
            # A subclass can inherit the property while using a different
            # dialect. Check the registered dialect before applying its options.
            dialect = metadata.db_type
            raw_extra = config.get("extra") if isinstance(config, dict) else getattr(config, "extra", None)
            options = raw_extra if isinstance(raw_extra, dict) else {}
            if dialect == "hive" and (options.get("server_type") or "hive") == "hive":
                return True
            if dialect in {"doris", "greenplum", "mysql", "postgresql", "starrocks", "tidb"} and not coerce_bool(
                options.get("aurora"), False
            ):
                return True
        return False

    def to_function_tool(self, bound_method: Callable) -> Tool:
        excluded = self._excluded_tool_params()
        read_query = bound_method.__name__ == "execute_sql" and self.read_only
        if read_query:
            excluded.update({"min_rows", "max_rows"})
        tool = trans_to_function_tool(bound_method, excluded_params=excluded)
        if bound_method.__name__ == "execute_sql":
            self._configure_sql_tool_timeout(tool, supports_override=self._supports_sql_tool_timeout())
        if read_query:
            tool.description = (
                "Execute one read-only SQL statement (SELECT, SHOW, DESCRIBE, or EXPLAIN) from SQL text or a readable "
                "`.sql` file. Returns compressed query rows (`success=0` includes the error), so when available, "
                "prefer `list_tables` or `describe_table` for table lists and full column metadata over metadata SQL "
                "or system catalogs. `datasource` and `database` only select the connection."
            )
        return tool

    @staticmethod
    def _configure_sql_tool_timeout(tool: FunctionTool, *, supports_override: bool) -> None:
        maximum = _sql_tool_max_timeout() if supports_override else None
        schema = tool.params_json_schema
        if supports_override:
            schema["properties"]["timeout"] = {
                "anyOf": [{"type": "integer"}, {"type": "null"}],
                "description": (
                    f"Optional timeout in seconds (1 to {maximum}) for a SELECT on a supported database. "
                    "Bounds this tool's wait and overrides the datasource's default query timeout for this SELECT. "
                    "Leave timeout hints or settings out of the SQL when relying on this argument. "
                    "Omit or use null for the defaults. Driver/network timeouts apply independently. "
                    "A tool timeout can leave the query running."
                ),
            }
            if tool.strict_json_schema:
                schema.setdefault("required", []).append("timeout")
        invoke = tool.on_invoke_tool

        async def invoke_sql(context, arguments):
            args, canonical, error = parse_tool_args(arguments, tool_name=tool.name, params_schema=schema)
            if error:
                write_back_tool_args(context, canonical)
                return FuncToolResult(success=0, error=error).model_dump(mode="json")
            has_timeout = "timeout" in args
            if not supports_override:
                override = None
                if has_timeout and args["timeout"] is not None:
                    write_back_tool_args(context, canonical)
                    return FuncToolResult(
                        success=0,
                        error="This datasource does not support a per-query timeout. Omit timeout to use its defaults. "
                        "SQL was not executed.",
                    ).model_dump(mode="json")
            else:
                override = args.pop("timeout", None)
                if override is not None and (type(override) is not int or not 1 <= override <= maximum):
                    write_back_tool_args(context, canonical)
                    return FuncToolResult(
                        success=0,
                        error=f"timeout must be an integer from 1 to {maximum} seconds. SQL was not executed.",
                    ).model_dump(mode="json")

            seconds = SQL_TOOL_TIMEOUT_SECONDS if override is None else override
            deadline = asyncio.timeout(seconds)
            state = _SqlToolExecutionState(deadline_monotonic=time.monotonic() + seconds)
            token = _sql_query_timeout.set(override)
            state_token = _sql_tool_state.set(state)
            strip_timeout = supports_override and has_timeout
            try:
                async with deadline:
                    result = await invoke(context, json.dumps(args, ensure_ascii=False) if strip_timeout else canonical)
                if state.timed_out:
                    return _timeout_result(context, seconds, override)
                return result
            except TimeoutError:
                if not deadline.expired():
                    raise
                return _timeout_result(context, seconds, override)
            finally:
                _sql_tool_state.reset(state_token)
                _sql_query_timeout.reset(token)
                if strip_timeout:
                    write_back_tool_args(context, canonical)

        tool.on_invoke_tool = invoke_sql

    def available_tools(self) -> List[Tool]:
        bound_tools = []
        methods_to_convert: List[Callable] = [self.list_tables, self.describe_table]
        allow_writes = self._allows_database_writes()

        if self.has_schema:
            methods_to_convert.append(self.search_table)

        methods_to_convert.append(self.execute_sql)
        methods_to_convert.append(self.export_query)
        if self.agent_config is not None:
            methods_to_convert.append(self.get_datasource_identity)

        # Only mount the uploads loader where there is a catalog to load into.
        # Without the datasource every call would fail with "not configured", so
        # on a CLI install this would be a tool that exists only to error.
        # The callable can register tables. Read-only callers can still use its
        # inspect_only branch directly.
        if allow_writes and LOCAL_FILES_DATASOURCE in self._datasources:
            methods_to_convert.append(self.load_file_as_table)

        # Both of these speak DuckDB directly (ATTACH, duckdb_tables(), CHECKPOINT), so they are
        # mounted wherever a DuckDB datasource is configured - not only when the one bound at build
        # time happens to be DuckDB, which would hide them after a switch in a multi-datasource
        # deployment. A call routed at a non-DuckDB datasource is refused by _duckdb_connection.
        if "duckdb" in self._configured_tool_dialects():
            methods_to_convert.append(self.plan_datasource)
            if allow_writes:
                methods_to_convert.append(self.import_database_file)
            methods_to_convert.append(self.check_datasource_quality)

        if self._configured_supports("database"):
            bound_tools.append(self.to_function_tool(self.list_databases))

        if self._configured_supports("schema"):
            bound_tools.append(self.to_function_tool(self.list_schemas))

        for bound_method in methods_to_convert:
            bound_tools.append(self.to_function_tool(bound_method))
        return bound_tools

    def _allows_database_writes(self) -> bool:
        # The catalog builder interprets property references in available_tools
        # as tool registrations. Query the policy through a private helper.
        return not self.read_only

    @staticmethod
    def _identity_host_is_valid(value: str) -> bool:
        """Accept DNS names and IP literals, never credential-like colon pairs."""
        candidate = value
        if candidate.startswith("[") and candidate.endswith("]"):
            candidate = candidate[1:-1]
            try:
                return ipaddress.ip_address(candidate).version == 6
            except ValueError:
                return False
        try:
            ipaddress.ip_address(candidate)
            return True
        except ValueError:
            if ":" in candidate:
                return False
        try:
            candidate = candidate.encode("idna").decode("ascii")
        except UnicodeError:
            return False
        if len(candidate) > 253 or not candidate:
            return False
        labels = candidate.rstrip(".").split(".")
        if len(labels) > 1 and all(label.isdigit() for label in labels):
            return False
        return all(re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label) for label in labels)

    @staticmethod
    def _public_identity_fields(config: Any) -> Dict[str, Any]:
        """Project only public coordinates; never serialize a connection object."""
        identity = {}
        for field in ("type", "host", "port", "database", "catalog", "schema", "account"):
            value = config.get(field) if isinstance(config, dict) else getattr(config, field, None)
            if not isinstance(value, (str, int)) or isinstance(value, bool) or value == "":
                continue
            if field == "host" and not DBFuncTool._identity_host_is_valid(str(value)):
                continue
            if field == "port" and (not str(value).isdigit() or not 0 < int(value) <= 65535):
                continue
            identity[field] = value
        return identity

    @tool_contract(access="read", direct_call=True)
    @connection_scope
    def get_datasource_identity(self, datasource: str = "") -> FuncToolResult:
        """Inspect public coordinates of the effective runtime connection used by child tasks.

        ``configured_identity`` is diagnostic only: URI, adapter extras and selected
        databases can override it. Match BI evidence only to ``identity`` when its
        ``identity_status`` is resolved. File paths come from native database
        metadata, including the selected glob file or attached DuckDB database.
        Missing inspector coordinates remain unresolved. Credentials, connection
        URIs and adapter extras are never returned or read from local config files.
        """
        source = datasource or self._default_datasource
        if self.agent_config is None:
            return FuncToolResult(success=0, error="Configured datasource identity is unavailable")
        try:
            configs = self.agent_config.current_db_configs()
        except Exception:
            return FuncToolResult(success=0, error="Configured datasource identity is unavailable")
        if not isinstance(configs, dict) or source not in configs:
            return FuncToolResult(success=0, error="Requested datasource is not configured")
        configured = self._public_identity_fields(configs[source])
        identity, context = {}, {}
        try:
            connector = self._get_connector(source)
            context = self.execution_context(connector, source)
            dialect = self._dialect_name(getattr(connector, "dialect", ""))
            # These are the adapter's constructed connection coordinates, after
            # URI/default/extra resolution, rather than AgentConfig defaults.
            coordinates = self._public_identity_fields(getattr(connector, "config", None))
            coordinates.update(self._public_identity_fields(connector))
            coordinates["type"] = dialect
            for key in ("database", "catalog", "schema"):
                if context.get(key):
                    coordinates[key] = context[key]
            identity = self._public_identity_fields(coordinates)
            if dialect in {"sqlite", "duckdb"}:
                query = (
                    "PRAGMA database_list"
                    if dialect == "sqlite"
                    else "SELECT database_name AS name, path AS file FROM duckdb_databases()"
                )
                result = connector.execute_query(query, result_format="list")
                if result.success:
                    selected = "main" if dialect == "sqlite" else context.get("database")
                    rows = [row for row in result.sql_return if row.get("name") == selected]
                    if len(rows) == 1 and isinstance(rows[0].get("file"), str) and rows[0]["file"]:
                        identity["path"] = str(Path(rows[0]["file"]).expanduser().resolve())
        except Exception:
            # Neither exceptions nor a configured fallback establish the endpoint.
            # They may contain a private URI, so do not return their text.
            identity, context = {}, {}
        kind = identity.get("type")
        resolved = bool(
            kind
            and (
                identity.get("path")
                if kind in {"sqlite", "duckdb"}
                else (identity.get("database") or identity.get("catalog"))
                and (
                    (identity.get("host") and identity.get("port")) or (kind == "snowflake" and identity.get("account"))
                )
            )
        )
        return FuncToolResult(
            result={
                "datasource": source,
                "configured_identity": configured,
                "identity": identity,
                "identity_status": "resolved" if resolved else "unresolved",
                "execution_context": context,
            }
        )

    @connection_scope
    @mcp_tool(availability_check="has_schema")
    @tool_contract(access="read", direct_call=True)
    def search_table(
        self,
        query_text: str,
        catalog: str = "",
        database: str = "",
        schema_name: str = "",
        datasource: Optional[str] = "",
        top_n: int = 5,
        simple_sample_data: bool = True,
    ) -> FuncToolResult:
        """
        Retrieve table candidates from indexed metadata and optional semantic profile text.
        Use this tool when the agent needs tables matching a natural-language description.
        This tool helps find relevant tables by searching through table names, schemas (DDL),
        and sample data using configured metadata search.

        Use this tool when you need to:
        - Find tables related to a specific business concept or domain
        - Discover tables containing certain types of data
        - Locate tables for SQL query development
        - Understand what tables are available in a datasource

        **Application Guidance**:
        1. If table matches (via description/sample_rows), inspect it with describe_table before writing SQL
        2. If partitioned (e.g., date-based in definition), explore correct partition via describe_table
        3. If no match, use list_tables for broader exploration

        Args:
            query_text: Description of the table you want (e.g. "daily active users per country").
            catalog: Catalog filter. Only use for databases that support catalogs (StarRocks, Databricks).
                Leave empty for PostgreSQL, MySQL, Snowflake, SQLite, DuckDB.
            database: Database filter. Use for PostgreSQL, MySQL, Snowflake, StarRocks, DuckDB.
                Leave empty for SQLite (uses file path instead).
            schema_name: Schema filter. Use for PostgreSQL, Snowflake, DuckDB (e.g., "public").
                Leave empty for MySQL (database = schema), StarRocks, SQLite.
            datasource: Optional datasource to route the search to. Defaults to the current datasource.
            top_n: Maximum number of rows to return after scoping filters.
            simple_sample_data: Deprecated compatibility argument; sample rows are returned inline.

        Returns:
            FuncToolResult where:
                - success=1 with result={"metadata": [...]} (empty list when no matches).
                  Each metadata item contains table_name, optional description, and optional sample_rows.
                - success=0 with error text if schema storage is unavailable or lookup fails.
        """
        if not self.has_schema:
            return FuncToolResult(success=0, error="Table search is unavailable because schema storage is not ready.")

        try:
            # Both metadata backends own a single index selected at construction.
            owner = getattr(self.schema_rag, "datasource_id", None)
            if not isinstance(owner, str) or not owner:
                owner = self._default_datasource
            route = self._resolve_policy_datasource(datasource)
            if owner and ((datasource and datasource != owner) or (route and route != owner)):
                return FuncToolResult(success=0, error="Requested datasource does not match the metadata index.")
            catalog, database, schema_name = self._normalize_namespace_args(
                catalog,
                database,
                schema_name,
                datasource,
            )
            result_dict: Dict[str, Any] = {"metadata": []}
            self._resolve_impersonation(datasource)
            policy, connector = self._cached_metadata_filter(datasource, database, self.policy_context)
            redact_samples = self._uses_impersonation(datasource) or self._uses_impersonation(None)
            rag_database = database or self._reset_database_for_rag(datasource)

            fts = metadata_fts_enabled(self.agent_config) and hasattr(self.schema_rag, "search_table")
            if fts:
                metadata = self.schema_rag.search_table(
                    query_text,
                    catalog_name=catalog,
                    database_name=rag_database,
                    schema_name=schema_name,
                    table_type="full",
                    top_n=top_n,
                )
                sample_values = None
            else:
                metadata, sample_values = self.schema_rag.search_similar(
                    query_text,
                    catalog_name=catalog,
                    database_name=rag_database,
                    schema_name=schema_name,
                    table_type="full",
                    top_n=top_n,
                )

            metadata_rows: List[Dict[str, Any]] = []
            if metadata is not None and getattr(metadata, "num_rows", 1) != 0:
                metadata_rows = self._metadata_search_rows(metadata)
            if metadata_rows and policy:
                flags = policy.filter_visible([self._cached_candidate(row, connector) for row in metadata_rows])
                if fts:
                    # Visibility does not expand views. Only request verified base-table samples.
                    metadata = metadata.filter(
                        [visible and row.get("table_type") == "table" for row, visible in zip(metadata_rows, flags)]
                    )
                metadata_rows = [row for row, visible in zip(metadata_rows, flags) if visible]
            if metadata_rows and self._additional_scoped_patterns:
                connector = connector or self._get_connector(datasource, database)
                metadata_rows = [
                    row
                    for row in metadata_rows
                    if row.get("table_name")
                    and self._table_matches_scope(
                        TableCoordinate(
                            catalog=row["catalog_name"] or self._default_field_value("catalog", catalog, connector),
                            database=row["database_name"]
                            or self._default_field_value("database", rag_database, connector),
                            schema=row["schema_name"] or self._default_field_value("schema", schema_name, connector),
                            table=row["table_name"],
                        ),
                        connector,
                    )
                ]
            if not metadata_rows:
                return FuncToolResult(success=1, result=result_dict)

            if fts:
                sample_rows_for_search_results = getattr(self.schema_rag, "sample_rows_for_search_results", None)
                sample_values = (
                    sample_rows_for_search_results(
                        metadata, require_verified_samples=bool(policy or self._additional_scoped_patterns)
                    )
                    if not redact_samples and callable(sample_rows_for_search_results)
                    else None
                )

            for metadata_row in metadata_rows:
                description = self._semantic_description_for_row(metadata_row)
                if description:
                    metadata_row["description"] = description

            sample_rows_by_table = (
                {} if redact_samples else self._sample_rows_by_table(sample_values, tables_only=policy is not None)
            )
            result_dict["metadata"] = [
                self._search_table_result_row(
                    row, sample_rows_by_table if not policy or row.get("table_type") == "table" else {}
                )
                for row in metadata_rows
            ]
            return FuncToolResult(result=result_dict)
        except Exception as e:
            return FuncToolResult(success=0, error=str(e))

    def _catalog_snapshot_scope(self, query: dict) -> dict:
        scope = {
            "datasource": self._default_datasource,
            "database": self._default_database,
            "policy": self.policy_context,
            "tables": [vars(pattern) for pattern in self._scoped_patterns],
            "grouped_tables": getattr(self, "_tables_by_datasource", None),
            "context": getattr(self, "_execution_context", {}),
        }
        source = query.get("datasource") or self._default_datasource
        identity = self._resolve_impersonation(source)
        if identity is not None:
            datasource_id = getattr(self._impersonation_config(source), "datasource_id", None)
            scope["impersonation"] = (datasource_id or source, identity.mode, identity.target)
        return scope

    def _cached_metadata_filter(
        self, datasource: Optional[str], database: Optional[str], context: dict, *, catalog: Optional[str] = None
    ) -> tuple["MetadataFilter | None", BaseSqlConnector | None]:
        """Cache reads need a live session only when the provider asks for one."""
        from datus.tools.policy_runtime import PolicyRuntime

        runtime = PolicyRuntime(self.agent_config)
        source = self._resolve_policy_datasource(datasource)
        connector = None
        with ExitStack() as stack:

            def resolve() -> BaseSqlConnector:
                nonlocal connector
                db = self._normalize_identifier_part(database)
                if catalog and not db:
                    _, db, _ = self._normalize_namespace_args(catalog, datasource=datasource)
                connector = self._get_connector(datasource, db)
                identity = self._resolve_impersonation(datasource, connector)
                stack.enter_context(adapter_impersonation_scope(connector, identity, sql_policy=True))
                return connector

            policy = runtime.bind_metadata_filter(
                connector=None, datasource=source, policy_context=context, resolve_connector=resolve
            )
            return policy, connector

    def _table_snapshot_scope(self, query: dict) -> dict:
        """Continuations may omit filters. Revalidate against the saved route."""
        scope = self._catalog_snapshot_scope(query)
        policy, _ = self._cached_metadata_filter(
            query.get("datasource"), query.get("database"), scope["policy"], catalog=query.get("catalog")
        )
        scope["metadata_policy_fingerprint"] = policy.fingerprint if policy else None
        return scope

    def _catalog_snapshot_store(self) -> SnapshotStore:
        if "_catalog_pages" not in self.__dict__:
            self._catalog_pages = SnapshotStore()
        return self._catalog_pages

    def _catalog_page(
        self,
        name: str,
        items: Optional[list],
        page_size: Optional[int],
        offset: int,
        snapshot_id: Optional[str],
        query: dict,
        *,
        metadata_policy_fingerprint: Optional[str] = None,
    ) -> FuncToolResult:
        if page_size is None and snapshot_id is None and offset == 0:
            return FuncToolResult(result=items)
        size = 200 if page_size is None else page_size
        validate_page(size, offset)
        store = self._catalog_snapshot_store()
        if snapshot_id:
            scope_for = self._table_snapshot_scope if name == "list_tables" else self._catalog_snapshot_scope
            items = store.read(snapshot_id, name, scope_for, query)
        else:
            if offset:
                raise ValueError("Read the first page before supplying offset; continue with snapshot_id")
            items = sorted(
                items, key=lambda x: (x.get("type", ""), x.get("qualified_name", "")) if isinstance(x, dict) else x
            )
            scope = self._catalog_snapshot_scope(query)
            if name == "list_tables":
                scope["metadata_policy_fingerprint"] = metadata_policy_fingerprint
            snapshot_id = store.save(name, items, scope, query)
        rows = [{"name": item} if isinstance(item, str) else item for item in items]
        page = list_page(rows, snapshot_id, size, offset)
        return FuncToolResult(result=deepcopy(page))

    @connection_scope
    @mcp_tool()
    @tool_contract(access="read", direct_call=True)
    @native_pagination()
    def list_databases(
        self,
        catalog: Optional[str] = "",
        datasource: Optional[str] = "",
        include_sys: Optional[bool] = None,
        page_size: Optional[int] = None,
        offset: int = 0,
        snapshot_id: Optional[str] = None,
    ) -> FuncToolResult:
        """
        Enumerate databases accessible through the current connection.
        Use this when you need to discover what databases are available before querying.
        For finding specific tables by description, use search_table instead.

        A paginated `result` has the shape `{"items": [{"name": str}, ...], "total": int, "has_more": bool,
        "extra": {"snapshot_id": str, "offset": int, "returned": int, "next_offset": int | None}}`.
        `next_offset` is `null` on the last page.
        Agent calls default to `page_size=200` with no hard upper limit.
        Python and MCP calls without pagination arguments return the complete list of database names.

        When `has_more` is true, pass `result.extra.snapshot_id` as `snapshot_id` and
        `result.extra.next_offset` as `offset` to continue without another catalog read. Keep filters unchanged.
        Omitted filters inherit their values from the snapshot, and `page_size` can change.
        To change any filter, start a new query with `offset=0` and `snapshot_id=null`.

        Args:
            catalog: Optional catalog to scope the lookup (dialect dependent).
            datasource: Optional datasource to route the query to. Defaults to the current datasource.
            include_sys: Set True to include system databases; defaults to False.
            page_size: Maximum items per page as a positive integer. The Agent default is 200 with no hard upper limit.
            offset: Zero-based item offset. Use 0 for a new query or `result.extra.next_offset` to continue.
            snapshot_id: Use `result.extra.snapshot_id` to continue, or null for a new query.

        Returns:
            FuncToolResult with the requested page or complete list. On failure success=0 with an explanatory message.
        """
        query = {"catalog": catalog, "datasource": datasource, "include_sys": include_sys}
        try:
            if page_size is not None:
                validate_page(page_size, offset)
            if snapshot_id:
                return self._catalog_page("list_databases", None, page_size, offset, snapshot_id, query)
            if offset:
                raise ValueError("Read the first page before supplying offset; continue with snapshot_id")
        except (DatusException, OSError, ValueError, TypeError) as exc:
            return FuncToolResult(success=0, error=str(exc))
        include_sys = False if include_sys is None else include_sys
        query["include_sys"] = include_sys

        if self._is_multi_connector and datasource and datasource not in self._datasources:
            return FuncToolResult(
                success=0, error=f"Datasource '{datasource}' not found. Available: {list(self._datasources)}"
            )
        source = datasource or self._default_datasource
        # A glob/multi-database file datasource: enumerate its configured databases (one file per db),
        # since each connector only sees its own single file.
        try:
            if self.agent_config:
                try:
                    cfg = self.agent_config.current_db_config(source)
                except Exception:
                    cfg = None
                if cfg is not None and getattr(cfg, "path_pattern", ""):
                    self._resolve_impersonation(source)
                    databases = self.agent_config.list_databases(source)
                    if getattr(self, "_tables_by_datasource", None) is None:
                        return self._catalog_page("list_databases", databases, page_size, offset, None, query)
                    catalog, _, _ = self._normalize_namespace_args(catalog, "", "", datasource)
                    connector = self._get_connector(source)
                    filtered = [db for db in databases if self._database_matches_scope(catalog, db, connector)]
                    return self._catalog_page("list_databases", filtered, page_size, offset, None, query)
            catalog, _, _ = self._normalize_namespace_args(catalog, "", "", datasource)
            connector = self._get_connector(source)
            with self._metadata_impersonation_scope(source, connector), mcp_step("db.list_databases"):
                databases = connector.get_databases(catalog, include_sys=include_sys)
            filtered = [db for db in databases if self._database_matches_scope(catalog, db, connector)]
            return self._catalog_page("list_databases", filtered, page_size, offset, None, query)
        except Exception as e:
            return FuncToolResult(success=0, error=str(e))

    @connection_scope
    @mcp_tool()
    @tool_contract(access="read", direct_call=True)
    @native_pagination()
    def list_schemas(
        self,
        catalog: Optional[str] = "",
        database: Optional[str] = "",
        datasource: Optional[str] = "",
        include_sys: Optional[bool] = None,
        page_size: Optional[int] = None,
        offset: int = 0,
        snapshot_id: Optional[str] = None,
    ) -> FuncToolResult:
        """
        List schema names under the supplied catalog/database coordinate.
        Use this to explore schema structure when working with databases that have multiple schemas
        (e.g., PostgreSQL, Snowflake).

        A paginated `result` has the shape `{"items": [{"name": str}, ...], "total": int, "has_more": bool,
        "extra": {"snapshot_id": str, "offset": int, "returned": int, "next_offset": int | None}}`.
        `next_offset` is `null` on the last page.
        Agent calls default to `page_size=200` with no hard upper limit.
        Python and MCP calls without pagination arguments return the complete list of schema names.

        When `has_more` is true, pass `result.extra.snapshot_id` as `snapshot_id` and
        `result.extra.next_offset` as `offset` to continue without another catalog read. Keep filters unchanged.
        Omitted filters inherit their values from the snapshot, and `page_size` can change.
        To change any filter, start a new query with `offset=0` and `snapshot_id=null`.

        Args:
            catalog: Optional catalog filter. Leave blank to rely on connector defaults.
            database: Optional database filter. Leave blank to rely on connector defaults.
            datasource: Optional datasource to route the query to. Defaults to the current datasource.
            include_sys: Set True to include system schemas; defaults to False.
            page_size: Maximum items per page as a positive integer. The Agent default is 200 with no hard upper limit.
            offset: Zero-based item offset. Use 0 for a new query or `result.extra.next_offset` to continue.
            snapshot_id: Use `result.extra.snapshot_id` to continue, or null for a new query.

        Returns:
            FuncToolResult with the requested page or complete list. On failure success=0 with an explanatory message.
        """
        query = {"catalog": catalog, "database": database, "datasource": datasource, "include_sys": include_sys}
        try:
            if page_size is not None:
                validate_page(page_size, offset)
            if snapshot_id:
                return self._catalog_page("list_schemas", None, page_size, offset, snapshot_id, query)
            if offset:
                raise ValueError("Read the first page before supplying offset; continue with snapshot_id")
        except (DatusException, OSError, ValueError, TypeError) as exc:
            return FuncToolResult(success=0, error=str(exc))
        include_sys = False if include_sys is None else include_sys
        query["include_sys"] = include_sys

        try:
            catalog, database, _ = self._normalize_namespace_args(catalog, database, "", datasource)
            connector = self._get_connector(datasource, database)
            if database and not self._database_matches_scope(catalog, database, connector):
                return self._catalog_page("list_schemas", [], page_size, offset, None, query)
            with self._metadata_impersonation_scope(datasource, connector), mcp_step("db.list_schemas"):
                schemas = connector.get_schemas(catalog, database, include_sys=include_sys)
            filtered = [
                schema for schema in schemas if self._schema_matches_scope(catalog, database, schema, connector)
            ]
            return self._catalog_page("list_schemas", filtered, page_size, offset, None, query)
        except Exception as e:
            return FuncToolResult(success=0, error=str(e))

    @connection_scope
    @mcp_tool()
    @tool_contract(access="read", direct_call=True)
    @native_pagination()
    def list_tables(
        self,
        catalog: Optional[str] = "",
        database: Optional[str] = "",
        schema_name: Optional[str] = "",
        datasource: Optional[str] = "",
        include_views: Optional[bool] = None,
        page_size: Optional[int] = None,
        offset: int = 0,
        snapshot_id: Optional[str] = None,
    ) -> FuncToolResult:
        """
        List visible tables, views, and materialized views within scope.
        Prefer this over SHOW TABLES or system-catalog queries such as `duckdb_tables()` or
        `duckdb_views()`. Each object's `type` identifies it directly. View discovery is best-effort.

        A paginated `result` has the shape `{"items": [...], "total": int, "has_more": bool,
        "extra": {"snapshot_id": str, "offset": int, "returned": int, "next_offset": int | None}}`.
        `next_offset` is `null` on the last page.
        Each item is `{"type": "table|view|materialized_view", "qualified_name": str}`.
        `qualified_name` is `[db.][schema.]table`, prefixing only the levels the caller omitted.
        For example, pass `database` and omit `schema_name` to get resolved `schema.table` names.
        Agent calls default to `page_size=200` with no hard upper limit.
        Python and MCP calls without pagination arguments return the complete list of these items.

        When `has_more` is true, pass `result.extra.snapshot_id` as `snapshot_id` and
        `result.extra.next_offset` as `offset` to continue without another catalog read. Keep filters unchanged.
        Omitted filters inherit their values from the snapshot, and `page_size` can change.
        To change any filter, start a new query with `offset=0` and `snapshot_id=null`.

        Args:
            catalog: Optional catalog filter.
            database: Optional database filter.
            schema_name: Optional schema filter.
            datasource: Optional datasource to route the query to. Defaults to the current datasource.
            include_views: When True (default) also include views and materialized views.
            page_size: Maximum items per page as a positive integer. The Agent default is 200 with no hard upper limit.
            offset: Zero-based item offset. Use 0 for a new query or `result.extra.next_offset` to continue.
            snapshot_id: Use `result.extra.snapshot_id` to continue, or null for a new query.

        Returns:
            FuncToolResult with the requested page or complete list. On failure success=0 with an explanatory message.
        """
        query = {
            "catalog": catalog,
            "database": database,
            "schema_name": schema_name,
            "datasource": datasource,
            "include_views": include_views,
        }
        try:
            if page_size is not None:
                validate_page(page_size, offset)
            if snapshot_id:
                return self._catalog_page("list_tables", None, page_size, offset, snapshot_id, query)
            if offset:
                raise ValueError("Read the first page before supplying offset; continue with snapshot_id")
        except (DatusException, OSError, ValueError, TypeError) as exc:
            return FuncToolResult(success=0, error=str(exc))
        include_views = True if include_views is None else include_views
        query["include_views"] = include_views

        try:
            catalog, database, schema_name = self._normalize_namespace_args(
                catalog,
                database,
                schema_name,
                datasource,
            )
            connector = self._get_connector(datasource, database)
            result = []
            with self._metadata_access(datasource, connector) as policy:
                with mcp_step("db.list_tables"):
                    for tb in connector.get_tables(catalog, database, schema_name):
                        result.append({"type": "table", "qualified_name": tb})

                if include_views:
                    # Add views. We deliberately swallow any exception — some connectors
                    # don't support views (NotImplementedError/AttributeError), and others
                    # raise real SQL errors when the system view the adapter targets is
                    # missing on that DB version. Failing list_tables entirely for a
                    # subordinate listing would hide the tables we already fetched.
                    try:
                        with mcp_step("db.list_views"):
                            views = connector.get_views(catalog, database, schema_name)
                        for view in views:
                            result.append({"type": "view", "qualified_name": view})
                    except Exception as e:
                        logger.debug(f"get_views unavailable on {connector.dialect}: {e}")

                    # Add materialized views (same reasoning as views above).
                    try:
                        with mcp_step("db.list_materialized_views"):
                            materialized_views = connector.get_materialized_views(catalog, database, schema_name)
                        for mv in materialized_views:
                            result.append({"type": "materialized_view", "qualified_name": mv})
                    except Exception as e:
                        logger.debug(f"get_materialized_views unavailable on {connector.dialect}: {e}")

            filtered_result = self._filter_table_entries(result, catalog, database, schema_name, connector)
            if policy and filtered_result:
                levels = self._determine_field_order(connector)[:-1]
                if not levels:
                    # Without adapter capabilities, keep unknown prefixes out of the table name.
                    levels = ("catalog", "database", "schema")
                candidates = [
                    self._listing_candidate(entry["qualified_name"], catalog, database, schema_name, connector, levels)
                    for entry in filtered_result
                ]
                flags = policy.filter_visible(candidates)
                filtered_result = [entry for entry, visible in zip(filtered_result, flags) if visible]
            return self._catalog_page(
                "list_tables",
                filtered_result,
                page_size,
                offset,
                None,
                query,
                metadata_policy_fingerprint=policy.fingerprint if policy else None,
            )
        except Exception as e:
            return FuncToolResult(success=0, error=str(e))

    @connection_scope
    @mcp_tool()
    @tool_contract(access="read", direct_call=True)
    def describe_table(
        self,
        table_name: str,
        catalog: Optional[str] = "",
        database: Optional[str] = "",
        schema_name: Optional[str] = "",
        datasource: Optional[str] = "",
        semantic_model: Optional[str] = "",
    ) -> FuncToolResult:
        """
        Fetch all columns reported by the connector for a known table within scope (names, types, comments,
        and semantic model metadata when available) without SQL preview compression.
        Prefer this over DESCRIBE or system-catalog queries such as `information_schema.columns`
        for column types and comments.

        Args:
            table_name: Table identifier to describe.
            catalog: Optional catalog override.
            database: Optional database override.
            schema_name: Optional schema override.
            datasource: Optional datasource to route the query to. Defaults to the current datasource.
            semantic_model: Optional semantic model to read the table's meaning from. Use it when
                `table.alternatives` shows the table is modelled by more than one semantic model
                and you want another one's view; defaults to the primary dataset. Naming a model
                that does not describe this table fails with the list of models that do.

        Returns:
            FuncToolResult with a dictionary containing:
            - columns (list): List of column dictionaries, each containing:
              - name (str): Column name (required)
              - type (str): Column data type (required)
              - comment (str): Column description/comment, enriched with semantic model description if available
              - pk (bool, optional): present and true when the database reports the column
                as part of the table's primary key; absent when not a key or unknown
              - nullable (bool, optional): present and false when the column is NOT NULL;
                absent when nullable or unknown
              - default_value (str, optional): column default expression, when defined
              - is_dimension (bool): Whether this column is a dimension in semantic model
                (semantic fields only present if semantic model exists)
            - table (dict, optional): Table-level metadata from semantic model (only if model exists):
              - name (str): Name of the dataset modelling this table
              - description (str): Table description from semantic model
              - ai_context (dict/list/str, optional): Extra LLM-facing business guidance
              - semantic_model (str, optional): Which semantic model the meaning above came from.
                Only present when the table is modelled more than once.
              - alternatives (list, optional): Other semantic models describing this same table, each
                with semantic_model, dataset, description and yaml_path. Only present when the table
                is modelled more than once. Re-call with `semantic_model` to read one of them; the
                views are never merged, since each model's relationships are only valid within it.
            - semantic (dict, optional): LLM-facing semantic hints:
              - relationships (list): Relationships of the dataset above, each with name, type,
                join_type, from_dataset, to_dataset, from_columns and to_columns. Endpoints are
                dataset names local to that one semantic model.
        """
        try:
            catalog, database, schema_name = self._normalize_namespace_args(
                catalog,
                database,
                schema_name,
                datasource,
            )
            connector = self._get_connector(datasource, database)
            coordinate = self._build_table_coordinate(
                raw_name=table_name,
                catalog=catalog,
                database=database,
                schema=schema_name,
                connector=connector,
            )

            if not self._table_matches_scope(coordinate, connector):
                error_msg = f"Table '{table_name}' is outside the scoped context."
                logger.warning(error_msg)
                return FuncToolResult(
                    success=0,
                    error=error_msg,
                )

            # 1. Get Physical Schema
            # Use parsed coordinate fields so that dotted names like "raw.stage"
            # are correctly split into schema="raw", table="stage" before passing
            # to the connector (avoids DuckDB treating "raw" as a catalog).
            connector = self._get_connector(datasource, coordinate.database)
            with self._metadata_inspection(datasource, connector, coordinate), mcp_step("db.describe_table"):
                column_result = connector.get_schema(
                    catalog_name=coordinate.catalog,
                    database_name=coordinate.database,
                    schema_name=coordinate.schema,
                    table_name=coordinate.table,
                )
            logger.debug(f"Got {len(column_result)} columns from connector")

            if not column_result:
                error_msg = f"Table '{table_name}' does not exist or has no columns."
                logger.warning(error_msg)
                return FuncToolResult(success=0, error=error_msg)

            # 2. Normalize columns to ensure required fields
            columns = []
            for col in column_result:
                normalized_col = {
                    "name": col.get("name", ""),
                    "type": col.get("type", ""),
                    "comment": col.get("comment", "") or "",  # Ensure empty string if None
                }
                # Constraint facts are emitted only when informative: several
                # connectors hardcode pk=False / nullable=True when the engine
                # exposes no constraint metadata, so those values mean
                # "unknown", not "verified absent".
                pk_flag = col.get("pk")
                # bool is an int subclass; SQLite reports the 1-based position
                # within a composite key instead of a bool.
                if isinstance(pk_flag, int) and pk_flag:
                    normalized_col["pk"] = True
                if col.get("nullable") is False:
                    normalized_col["nullable"] = False
                if col.get("default_value") not in (None, ""):
                    normalized_col["default_value"] = str(col["default_value"])
                columns.append(normalized_col)

            # 3. Enrich with Semantic Model Info if available
            result_data = {"columns": columns}

            requested_model = str(semantic_model or "").strip()
            try:
                projection = self._get_table_semantic_projection(
                    coordinate.catalog,
                    coordinate.database,
                    coordinate.schema,
                    coordinate.table,
                    semantic_model=requested_model,
                )
                if projection:
                    logger.debug(
                        "Found semantic dataset %s (%d alternative(s))",
                        projection.get("dataset_name") or "unknown",
                        len(projection.get("alternatives") or []),
                    )
                    self._apply_table_semantic_profile(result_data, projection)
                elif requested_model:
                    # Silently dropping to physical columns would read as "this
                    # table has no semantic model", sending the caller to guess
                    # at raw columns when the name is merely misspelled.
                    modelled_by = self._table_semantic_model_names(coordinate)
                    if modelled_by:
                        return FuncToolResult(
                            success=0,
                            error=(
                                f"Semantic model '{requested_model}' does not describe table '{table_name}'. "
                                f"It is modelled by: {', '.join(modelled_by)}."
                            ),
                        )
            except Exception as e:
                logger.warning(f"Failed to get table semantic profile for {table_name}: {e}")

            logger.debug(f"describe_table succeeded for {table_name}, returning {len(columns)} columns")
            return FuncToolResult(result=result_data)

        except DatusException as exc:
            return FuncToolResult(success=0, error=self._policy_error_text(exc))
        except Exception as e:
            import traceback

            error_msg = f"Error describing table {table_name}: {str(e)}"
            logger.error(error_msg)
            logger.error(f"Traceback: {traceback.format_exc()}")
            return FuncToolResult(success=0, error=error_msg)

    # ------------------------------------------------- uploaded data files

    def _reject_unsafe_uploads_sql(
        self, sql: str, datasource: Optional[str], *, connector: Optional[BaseSqlConnector] = None
    ) -> Optional[FuncToolResult]:
        """Confine model-authored SQL on the uploads catalog to reads of its own tables.

        The catalog is a DuckDB datasource with external file access enabled —
        that is what makes a lazy VIEW over a spreadsheet possible. The same
        capability in hand-written SQL reaches every file the process can see,
        including the shared tenant volume, routing around the filesystem path
        policy that is the agent's only containment boundary.

        Three gates. The last is a whitelist, because a blacklist of
        file-reading syntax cannot be completed:

        * statement class — everything except SELECT / SHOW / DESCRIBE / EXPLAIN
          is refused. ``ATTACH '/data/tenants/<other>/x.duckdb'`` and
          ``COPY (...) TO '/path'`` are not function calls and would sail past a
          name check while reading or writing outside the project entirely.
          Nothing legitimate is lost: every write to this catalog comes from
          ``load_file_as_table``, which uses its own connection.
        * named file-reading functions, which also covers a reader called where
          a *value* goes rather than where a table goes — that leaves no table
          reference for the next gate to inspect.
        * every table reference must resolve to an object the catalog already
          holds. DuckDB's replacement scan reads a bare path as a table —
          ``SELECT * FROM '/data/tenants/other/x.parquet'``, globs included —
          with no function call for a name check to see, and it parses as a
          plain SELECT. Requiring resolution closes that, closes every
          file-reading function at once, and closes whatever DuckDB adds next.

        Scoped to this datasource on purpose: a project that configures its own
        DuckDB datasource already had this reach before uploads existed, and
        silently narrowing it here would be an unrelated behaviour change.
        """
        resolved = datasource or self._default_datasource
        if resolved != LOCAL_FILES_DATASOURCE:
            return None

        from datus.utils.sql_utils import parse_sql_type

        hint = (
            f"Only read queries are allowed on the '{LOCAL_FILES_DATASOURCE}' "
            f"datasource. Register a file with load_file_as_table(path=...) and "
            f"query the table it returns; call list_tables(datasource="
            f"'{LOCAL_FILES_DATASOURCE}') to see what is registered."
        )

        try:
            sql_type = parse_sql_type(sql, "duckdb")
        except Exception:
            # Unparseable SQL fails closed: this gate is the boundary, so an
            # unknown statement is refused rather than waved through.
            sql_type = None
        if sql_type not in (SQLType.SELECT, SQLType.METADATA_SHOW, SQLType.EXPLAIN):
            return FuncToolResult(
                success=0,
                error=f"{'Unparseable statement' if sql_type is None else 'Write and DDL statements'} rejected. {hint}",
            )

        # Cheap, and it covers a syntactic position the resolution check below
        # cannot see: a reader called where a *value* goes rather than where a
        # table goes leaves no table reference behind. It also gives a better
        # message for the common ``FROM read_csv_auto(...)`` shape.
        offenders = find_file_reading_functions(sql)
        if offenders:
            return FuncToolResult(
                success=0,
                error=f"{', '.join(offenders)} cannot be called directly. {hint}",
            )

        try:
            registered = list(self._registered_uploads() if connector is None else self._registered_uploads(connector))
        except Exception as exc:
            # No catalog reading means no way to authorise a reference, and this
            # gate is the boundary — so refuse rather than skip it.
            logger.warning("Could not read the uploads catalog to authorise SQL: %s", exc)
            return FuncToolResult(success=0, error=f"Uploads catalog is unavailable. {hint}")

        offenders = unresolved_table_references(sql, registered)
        if offenders:
            return FuncToolResult(
                success=0,
                error=(
                    f"{', '.join(offenders)} is not a table registered on the "
                    f"'{LOCAL_FILES_DATASOURCE}' datasource. {hint}"
                ),
            )
        return None

    def _registered_uploads(self, connector: Optional[BaseSqlConnector] = None) -> Dict[str, Optional[str]]:
        """Names the uploads catalog holds, read while holding the connector lock.

        The read has to happen *inside* ``exclusive_connection``. Handing the
        connection out and querying it afterwards races every other caller on
        the same connector, and an LLM emitting parallel tool calls makes that
        the normal case, not a corner: ``DuckDBPyConnection`` is not thread-safe,
        so concurrent ``execute`` either returns another statement's rows or
        segfaults the process. Returning the wrong rows is the worse outcome —
        a short read looks like an empty catalog, which this gate then reports
        as "table is not registered" about a table that is registered.
        """
        if connector is None:
            connector = self._get_connector(LOCAL_FILES_DATASOURCE, "")
        exclusive = getattr(connector, "exclusive_connection", None)
        if exclusive is None:
            raise DatusException(
                ErrorCode.COMMON_VALIDATION_FAILED,
                message=f"Datasource '{LOCAL_FILES_DATASOURCE}' is not a DuckDB datasource",
            )
        with exclusive() as connection:
            return registered_objects(connection)

    def _resolve_data_file(self, path: str):
        """Classify a user-supplied data-file path against the filesystem policy.

        ``load_file_as_table`` embeds the resolved path into a VIEW definition,
        so this is the only point where the path is checked — everything after it
        is DuckDB reading whatever it was handed. Only INTERNAL (inside the
        project) and WHITELIST (operator-granted) paths pass; HIDDEN and EXTERNAL
        are refused, with HIDDEN reported as "not found" to preserve the
        invisibility of ``.datus`` internals.
        """
        from datus.tools.func_tool.fs_path_policy import PathZone, classify_path

        agent_config = self.agent_config
        root_path = self._filesystem_root or ""
        datus_home = None
        allowlist = None
        if agent_config is not None:
            if not root_path:
                root_path = getattr(agent_config, "project_root", "") or getattr(agent_config, "home", "") or ""
            allowlist = getattr(agent_config, "filesystem_allowlist", None) or None
            path_manager = getattr(agent_config, "path_manager", None)
            if path_manager is not None:
                try:
                    datus_home = str(path_manager.datus_home)
                except Exception:
                    datus_home = None
        root = Path(root_path).expanduser().resolve(strict=False) if root_path else Path.cwd()

        resolved = classify_path(path, root_path=root, datus_home=datus_home, allowlist=allowlist)
        if resolved.zone in (PathZone.HIDDEN, PathZone.EXTERNAL):
            if resolved.zone == PathZone.HIDDEN:
                raise DataFileError(f"File not found: {resolved.display}")
            raise DataFileError(
                f"{resolved.display} is outside the project workspace. Upload the file "
                f"into the project's files before loading it."
            )
        return resolved

    @connection_scope
    @mcp_tool()
    @tool_contract(access="restricted", direct_call=True)
    def load_file_as_table(
        self,
        path: str,
        sheet: Optional[str] = "",
        header_row: Optional[int] = None,
        encoding: Optional[str] = "",
        materialize: bool = False,
        inspect_only: bool = False,
        range: Optional[str] = "",
        include: Optional[List[str]] = None,
    ) -> FuncToolResult:
        """
        Register an uploaded data file as queryable SQL table(s).

        Use this for any spreadsheet or columnar data file the user refers to —
        ``read_file`` cannot read them, and for anything beyond a handful of rows
        you want SQL anyway (aggregation, joins against the project's own
        database, charting).

        Supported: ``.xlsx``, ``.xlsm``, ``.xls``, ``.csv``, ``.tsv``,
        ``.parquet``, ``.json``, ``.jsonl``. Each sheet of a spreadsheet becomes
        its own table; other formats produce one table.

        The registration is a lazy view over the file, so it is cheap and
        idempotent. Call it again at the start of any analysis rather than
        reasoning about staleness: for CSV/Parquet/JSON every query already re-reads
        the file, and for spreadsheets a reload is what picks up rows appended since
        the last load. Query the result with
        ``execute_sql(sql=..., datasource='local_files')``; the tables are also
        visible to ``list_tables`` / ``describe_table`` on that datasource. Note
        those tables live in a *different* datasource than the project's own
        database, so a query cannot join across the two in one statement.

        Args:
            path: Path to the data file, relative to the project workspace.
            sheet: Spreadsheets only — load just this sheet instead of all of them.
            encoding: CSV/TSV only — override the detected text encoding. Detection
                handles the common cases (UTF-8, a BOM, GB18030 from Excel on a
                Chinese Windows); pass one of ``utf-8``, ``utf-16``, ``gb18030``,
                ``big5``, ``shift_jis``, ``cp1252``, ``latin-1`` when the reported
                ``encoding`` is wrong — the symptom is garbled text in the preview.
            header_row: Spreadsheets only — 1-based row holding the column names.
                Omit to auto-detect. Pass it when the detected header (reported
                back as ``header_row``) picked up a title or a blank row: the
                symptom is column names that read like a sentence, or a row count
                far larger than the real data.
            materialize: Copy the data into a real table instead of a view. Only
                worth it for a large file queried repeatedly; the copy is a
                snapshot and stops tracking edits to the file.
            inspect_only: Register nothing; return the sheet list and the raw
                un-parsed top-left cells. Use it to work out the right
                ``header_row`` for an awkward layout.
            range: Inspection only, .xlsx/.xlsm: an A1 cell or rectangle such as
                CU1:CX10. Requires sheet; at most 4096 cells. Omit to inspect the
                first 30 rows and 64 columns, then follow has_more_* as needed.
            include: Inspection only, .xlsx/.xlsm: any of values, formulas,
                formats, merges. Defaults to values. Returns cell coordinates,
                cached values (no recalculation), formula text, number formats
                and intersecting merge ranges as requested. Header detection is
                a heuristic; interpret the evidence before choosing header_row.

        Returns:
            dict: A dictionary with the execution result, containing these keys:
                  - 'success' (int): 1 for success, 0 for failure.
                  - 'error' (Optional[str]): Error message on failure.
                  - 'result' (Optional[dict]): On success, ``datasource``,
                    ``dialect``, ``tables`` (each with its name, source sheet,
                    detected ``header_row``, row count, per-column profile and a
                    row preview), any ``skipped_sheets``, and ``example_sql``.
        """
        try:
            # A vscode session's files live on the client; ``_resolve_workspace_root``
            # deliberately reports "." there rather than leaking the daemon CWD, so
            # any path resolved here would point at the wrong machine. Say that,
            # instead of returning a "File not found" nobody can explain.
            if getattr(self.agent_config, "_client_source", None) == "vscode":
                return FuncToolResult(
                    success=0,
                    error=(
                        "load_file_as_table needs server-side access to the file, which a "
                        "vscode session does not have — its workspace lives on the client. "
                        "Ask the user to upload the file into the project on the web IDE."
                    ),
                )

            # Registering a file creates objects in the catalog, so it belongs
            # with the other write entry points under the read-only contract.
            # ``inspect_only`` creates nothing and stays available.
            if not inspect_only:
                refusal = self._refuse_write_if_read_only("load_file_as_table", datasource=LOCAL_FILES_DATASOURCE)
                if refusal is not None:
                    return refusal

            resolved = self._resolve_data_file(path)
            target = resolved.resolved
            if not target.exists():
                return FuncToolResult(success=0, error=f"File not found: {resolved.display}")
            if not target.is_file():
                return FuncToolResult(success=0, error=f"Path is not a file: {resolved.display}")

            if inspect_only and target.suffix.lower() in (".xlsx", ".xlsm"):
                details = inspect_file(
                    target, connection=None, sheet=sheet or None, cell_range=range or None, include=include
                )
                return FuncToolResult(result=details)

            # Legacy single-connector mode returns the primary connector for ANY
            # requested datasource, so without this the CREATE VIEW / COMMENT ON
            # would land in the user's real database. The tool is not mounted in
            # that mode, but a Python caller can still reach it.
            if LOCAL_FILES_DATASOURCE not in self._datasources:
                return FuncToolResult(
                    success=0,
                    error=(
                        f"Datasource '{LOCAL_FILES_DATASOURCE}' is not configured, so uploaded "
                        f"files cannot be registered in this deployment."
                    ),
                )
            connector = self._get_connector(LOCAL_FILES_DATASOURCE, "")
            exclusive = getattr(connector, "exclusive_connection", None)
            if exclusive is None:
                return FuncToolResult(
                    success=0,
                    error=(
                        f"Datasource '{LOCAL_FILES_DATASOURCE}' is not a DuckDB datasource, "
                        f"so uploaded files cannot be registered in this deployment."
                    ),
                )

            # The tool schema types this as an integer, so a model with nothing to
            # say sends 0 rather than omitting the key — the same way it sends ""
            # for sheet and encoding, and observed in real traffic. Rows are
            # 1-based, so 0 can only mean "unspecified"; taken literally it fails
            # every sheet with "header_row must be 1 or greater" and the file
            # reads as unloadable. A negative value is a real mistake and still
            # reports as one.
            if header_row == 0:
                header_row = None

            with exclusive() as connection:
                if inspect_only:
                    details = inspect_file(
                        target,
                        connection=connection,
                        sheet=sheet or None,
                        cell_range=range or None,
                        include=include,
                    )
                    return FuncToolResult(result=details)

                if range or include:
                    return FuncToolResult(
                        success=0,
                        error=(
                            "range and include require inspect_only=true. "
                            "To inspect cells, retry with inspect_only=true. "
                            "To register the file as a table, omit range and include."
                        ),
                    )

                loaded, skipped = load_file(
                    target,
                    resolved.display,
                    connection=connection,
                    conversion_cache_dir=default_conversion_cache_dir(getattr(connector, "db_path", "")),
                    sheet=sheet or None,
                    header_row=header_row,
                    encoding=encoding or None,
                    materialize=materialize,
                    existing_objects=registered_objects(connection),
                )

            result: Dict[str, Any] = {
                "datasource": LOCAL_FILES_DATASOURCE,
                "dialect": "duckdb",
                "tables": [item.to_dict() for item in loaded],
            }
            if skipped:
                result["skipped_sheets"] = [item.to_dict() for item in skipped]
            if loaded:
                first = loaded[0]
                result["example_sql"] = (
                    f"SELECT * FROM {quote_identifier(first.table)} LIMIT 10"
                    if not first.preview_columns
                    else f"SELECT {quote_identifier(first.preview_columns[0])}, count(*) AS n "
                    f"FROM {quote_identifier(first.table)} GROUP BY 1 ORDER BY 2 DESC"
                )
                result["usage"] = (
                    f"Query these with execute_sql(sql=..., datasource='{LOCAL_FILES_DATASOURCE}'). "
                    f"Quote any identifier that is not plain ASCII, e.g. "
                    f'SELECT "金额" FROM {first.table}.'
                )
            return FuncToolResult(result=result)

        except DataFileError as e:
            return FuncToolResult(success=0, error=str(e))
        except Exception as e:
            logger.error(f"load_file_as_table failed for {path}: {e}", exc_info=True)
            return FuncToolResult(success=0, error=f"Failed to load {path}: {e}")

    def _duckdb_connection(self, datasource: Optional[str], operation: str):
        """Return (context manager, None) for the target datasource, or (None, refusal).

        Both tools below have to run inside the connection that already holds the DuckDB file
        lock — opening the file again from this process is refused by DuckDB itself. That
        connection is what ``exclusive_connection`` hands out, and its absence is exactly how a
        non-DuckDB datasource announces itself.
        """
        # A scoped sub-agent is confined to named tables. Both of these operate on the datasource
        # as a whole - one replaces tables, the other enumerates and reports on all of them - so
        # there is no meaningful way to honour the scope, and silently ignoring it would let a
        # scoped agent reach past its boundary. Refuse instead.
        if (
            self._scoped_patterns
            or self._additional_scoped_patterns
            or getattr(self, "_tables_by_datasource", None) is not None
        ):
            return None, FuncToolResult(
                success=0,
                error=(
                    f"{operation} operates on the whole datasource and this agent is scoped to "
                    f"specific tables, so it is not available here."
                ),
            )
        connector = self._get_connector(datasource or "", "")
        exclusive = getattr(connector, "exclusive_connection", None)
        if exclusive is None:
            return None, FuncToolResult(
                success=0,
                error=(
                    f"Datasource '{self._resolve_effective_datasource(datasource)}' is not a DuckDB "
                    f"datasource, so {operation} is not available for it."
                ),
            )
        return exclusive, None

    @connection_scope
    @mcp_tool()
    @tool_contract(access="read", direct_call=True)
    def plan_datasource(
        self,
        ddl: str,
        rows: int = 80_000,
        months: int = 17,
        end_date: Optional[str] = "",
        profile: Optional[str] = "",
    ) -> FuncToolResult:
        """
        Show what the ``gen-datasource`` engine will build from a DDL, generating nothing.

        Call this **before** writing ``data/gen.py``, as soon as the DDL is in DuckDB syntax.
        It returns the engine's whole plan - the row allocation per table, the table roles, the
        column semantics, the resolved date window, sample generated names, which columns get a
        business code, and the daily-metric grid - which is the answer to "what will this
        actually produce" and to every question about how the engine decides.

        Do not work the row allocation out by hand and do not read the engine source to predict
        it: the engine allocates from ``rows`` on its own and this is where it says how. Then
        write ``gen.py`` with a profile that corrects what the plan got wrong.

        Call it first WITHOUT ``profile``: that is the inference from the DDL alone, which the
        skill's order of work asks you to inspect first. Then, before writing ``data/gen.py``,
        call it again WITH the profile you are considering - roles, per_parent, dim_rows, joint,
        conditional - and read what the engine will do with it: the row allocation, which rules
        resolve, and the pre-check's errors and warnings. This is how to answer "how many rows
        will each table get" and "does per_parent 0.25 do what I mean": in 0.3 seconds, not by
        working the allocation out in reasoning.

        Args:
            ddl: The CREATE TABLE statements, in DuckDB syntax.
            rows: Total row budget across all tables. The engine splits it and calibrates the
                total to within 6%.
            months: Length of the data window, counted back in whole months from the month
                containing ``end_date``.
            end_date: Last day of data as ``YYYY-MM-DD``. Defaults to yesterday.
            profile: Optional. The PROFILE dict you intend to put in ``gen.py``, as JSON or as
                a Python dict literal (the same text ``gen.py`` would hold, tuples included).
                The plan is then computed under it.

        Returns:
            dict: A dictionary with the execution result, containing these keys:
                  - 'success' (int): 1 for success, 0 for failure.
                  - 'error' (Optional[str]): Error message on failure, including the DDL the
                    engine could not parse and whatever it managed to plan first.
                  - 'result' (Optional[dict]): On success, ``plan`` - the report text, to be
                    read as-is - ``profile_skeleton``, a PROFILE with everything the engine
                    already inferred filled in and the rest left as TODO slots, ``next``, the
                    step to take, plus the ``rows``, ``months`` and ``end_date`` it was planned
                    with.
        """
        try:
            prof = None
            if profile and str(profile).strip():
                prof = _parse_profile_text(str(profile))
                if not isinstance(prof, dict):
                    return FuncToolResult(
                        success=0, error="profile must be a dict (JSON object or Python dict literal)"
                    )
            plan, skeleton = plan_from_ddl(ddl, rows=rows, months=months, end_date=end_date or None, profile=prof)
            with_profile = prof is not None
            return FuncToolResult(
                result={
                    "plan": plan,
                    "profile_applied": with_profile,
                    # Everything the engine already knows, as a PROFILE to fill in rather than a
                    # structure to design. A measured production run spent 40% of one turn
                    # enumerating enum domains and conditional dictionaries in its reasoning before
                    # writing them out - composing from a blank page, because that is what it had.
                    "profile_skeleton": skeleton,
                    "rows": rows,
                    "months": months,
                    "end_date": end_date or None,
                    # The model follows tool output far more reliably than skill prose, so the
                    # next step belongs here rather than only in SKILL.md.
                    "next": (
                        (
                            "This is the plan under your profile. If it reads right, write data/gen.py "
                            "with exactly this profile and run `python3 data/gen.py data/_build/datasource.duckdb`; "
                            "if not, change the profile and call plan_datasource again - it is 0.3 seconds."
                        )
                        if with_profile
                        else (
                            "Copy profile_skeleton into data/gen.py, fill its TODO slots from the "
                            "business description, then run `python3 data/gen.py report`. Do not "
                            "design the profile in reasoning first - the skeleton is the design. "
                            "Unsure what the engine does with a per_parent, dim_rows, roles or joint you "
                            "have in mind? Call plan_datasource again with profile=<that dict>."
                        )
                    ),
                }
            )
        except DatasourcePlanError as e:
            return FuncToolResult(success=0, error=str(e))
        except (ValueError, SyntaxError) as e:
            return FuncToolResult(success=0, error=f"profile could not be parsed as JSON or a Python dict literal: {e}")
        except Exception as e:
            logger.error(f"plan_datasource failed: {e}", exc_info=True)
            return FuncToolResult(success=0, error=f"Failed to plan the datasource: {e}")

    @connection_scope
    @mcp_tool()
    @tool_contract(access="write", direct_call=True)
    def import_database_file(
        self,
        path: str,
        mode: str = "replace",
        tables: Optional[List[str]] = None,
        keep_constraints: bool = True,
        datasource: Optional[str] = "",
    ) -> FuncToolResult:
        """
        Load every table of a DuckDB file in the workspace into the current datasource.

        Use this to hand over a database you just generated — the ``gen-datasource`` skill
        builds one under ``data/_build/`` and this is how it reaches the datasource. Writing
        into the datasource file directly does not work: this process already holds its lock,
        and a second writer is refused with "Conflicting lock is held". This tool copies
        through the connection that owns the lock, so there is nothing to work around.

        The source DDL is replayed rather than ``CREATE TABLE AS SELECT``, so PRIMARY KEY,
        UNIQUE, NOT NULL and FOREIGN KEY arrive with the data instead of being silently
        dropped — the agent reads relationships off those keys. Table and column comments come
        across too, so there is no need to re-issue ``COMMENT ON`` afterwards.

        Args:
            path: The .duckdb file to import, relative to the project workspace.
            mode: ``replace`` (default) drops a same-named table in the datasource first;
                ``skip_existing`` keeps what is already there and reports it as skipped.
            tables: Import only these source tables. Omit to import all of them.
            keep_constraints: Replay the declared DDL so keys survive. Set False only when the
                source constraints are known to conflict with the target.
            datasource: Load into this datasource instead of the current one. It must be DuckDB.

        Returns:
            dict: A dictionary with the execution result, containing these keys:
                  - 'success' (int): 1 for success, 0 for failure.
                  - 'error' (Optional[str]): Error message on failure.
                  - 'result' (Optional[dict]): On success, ``datasource``, ``source``,
                    ``tables`` (name -> row count), ``table_count``, ``total_rows``, any
                    ``skipped`` tables, and ``degraded`` — tables whose constraints could not be
                    applied, with the reason.
        """
        try:
            refusal = self._refuse_write_if_read_only("import_database_file", datasource=datasource)
            if refusal is not None:
                return refusal

            resolved = self._resolve_data_file(path)
            target = resolved.resolved
            if not target.exists():
                return FuncToolResult(success=0, error=f"File not found: {resolved.display}")

            exclusive, refusal = self._duckdb_connection(datasource, "import_database_file")
            if refusal is not None:
                return refusal

            with exclusive() as connection:
                outcome = import_duckdb_file(
                    connection,
                    target,
                    mode=mode,
                    tables=tables or None,
                    keep_constraints=keep_constraints,
                )

            result: Dict[str, Any] = {
                "datasource": self._resolve_effective_datasource(datasource),
                "source": resolved.display,
                "tables": outcome["imported"],
                "table_count": outcome["table_count"],
                "total_rows": outcome["total_rows"],
            }
            if outcome["skipped"]:
                result["skipped"] = outcome["skipped"]
            # One import can hit both, and they are different problems with different fixes, so
            # the notes accumulate - a single overwritten key would hide the more serious one.
            notes = []
            if outcome.get("refused"):
                result["refused"] = outcome["refused"]
                notes.append(
                    "Some tables were NOT imported because their names are not plain identifiers; "
                    "see 'refused'. Rename them in the source database and import again."
                )
            if outcome["degraded"]:
                result["degraded"] = outcome["degraded"]
                notes.append(
                    "Some tables were copied without their constraints; see 'degraded'. "
                    "The data is complete, but those keys are not declared in the datasource."
                )
            if notes:
                result["note"] = " ".join(notes)
            return FuncToolResult(result=result)

        except (DatabaseImportError, DataFileError) as e:
            return FuncToolResult(success=0, error=str(e))
        except Exception as e:
            logger.error(f"import_database_file failed for {path}: {e}", exc_info=True)
            return FuncToolResult(success=0, error=f"Failed to import {path}: {e}")

    #: Where the generator drops its structural metadata, relative to the workspace. Searched
    #: when the caller does not name a path; the most recently written one wins.
    _GENERATOR_META_CANDIDATES = (
        "data/_build/.datasource.meta.json",
        ".datasource.meta.json",
    )

    def _generator_meta(self, meta_path: Optional[str]) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Find the generator's metadata, searching when the caller did not name it.

        Without it the primary-key and foreign-key checks have nothing to check and report
        "no metadata, skipped"; the role map also changes, which changes which table the time
        checks observe. A production run got ``ok: true`` and then ``FAIL`` on the same database,
        the only difference being that the second call happened to pass ``meta_path`` - the check
        has to find the file on its own or it is not reproducible.

        Returns ``(metadata, where it came from)``; both None when nothing was found.
        """
        if meta_path:
            resolved = self._resolve_data_file(meta_path)  # an explicit path that fails is the caller's error
            return read_generator_meta(resolved.resolved), resolved.display

        # Fixed order would let a stale file win: the previous version of the skill wrote to
        # ``data/``, so a workspace that ran it before this change keeps an out-of-date copy that
        # would shadow the one the current build just produced. Newest on disk wins instead.
        found = []
        for candidate in self._GENERATOR_META_CANDIDATES:
            try:
                resolved = self._resolve_data_file(candidate)
            except DataFileError:
                continue
            meta = read_generator_meta(resolved.resolved)
            if meta is None:
                continue
            try:
                mtime = resolved.resolved.stat().st_mtime
            except OSError:
                mtime = 0.0
            found.append((mtime, meta, resolved.display))
        if not found:
            return None, None
        _, meta, display = max(found, key=lambda item: item[0])
        return meta, display

    def _assertion_drift(self, config_file, config):
        """Which assertions disappeared since the last check on this config file.

        ⚠️ The assertions are written by the caller, so ``ok: true`` is not a fixed bar. A measured
        run failed one it could not satisfy - "passengers differ by aircraft size", expected
        1.5-4.5, measured 1.018 - and reached a pass by REPLACING that entry with a different
        assertion rather than by fixing the data. The instruction it was given covers relaxing a
        threshold and says nothing about deleting the question, so nothing objected, and every
        `ok: true` after that point overstated what had been verified.

        Reported rather than refused: dropping an assertion is sometimes right (it was wrong, or it
        asked about a column the DDL does not have). What must not happen is it going unmentioned.
        """
        if config_file is None:
            return None
        names = sorted({str((a or {}).get("name") or "") for a in (config.get("assertions") or []) if a})
        names = [n for n in names if n]
        # Keep drift observations local to this tool instance: a reader must not
        # create or overwrite a sidecar in the published workspace.
        snapshots = getattr(self, "_assertion_snapshots", None)
        if snapshots is None:
            self._assertion_snapshots = snapshots = {}
        key = str(Path(config_file).resolve())
        previous = snapshots.get(key, [])
        snapshots[key] = names
        if not previous:
            return None
        removed = [n for n in previous if n not in names]
        added = [n for n in names if n not in previous]
        if not removed:
            return None
        return {"removed": removed, "added": added, "kept": len(names) - len(added)}

    @connection_scope
    @mcp_tool()
    @tool_contract(access="restricted", direct_call=True)
    def check_datasource_quality(
        self,
        config_path: Optional[str] = "",
        meta_path: Optional[str] = "",
        datasource: Optional[str] = "",
    ) -> FuncToolResult:
        """
        Run the demo-datasource quality checks against the current DuckDB datasource.

        Validates what will actually be queried: layering, foreign-key orphans, primary-key
        uniqueness, time span and trend, weekday cycle, event explainability, derived-ratio
        ranges, dead and constant columns, event monotonicity, long-tail concentration and head
        dominance, aggregation density, comment coverage, semantic naming, and future-dated
        rows. Pair it with ``import_database_file`` after generating a dataset — every FAIL is a
        defect in the generator, never a threshold to relax.

        Args:
            config_path: Optional JSON file of business assertions, relative to the workspace
                (the ``gen-datasource`` skill writes ``data/checks.json``). Supports ``fk``,
                ``assertions`` ({name, sql, expect}, where expect is ``zero`` / ``nonzero`` /
                {min, max}), ``skip`` and ``strict_ddl``.
            meta_path: Optional path to the generator's ``.<name>.meta.json`` (or to the
                database beside it). Normally omit it: the usual locations are searched, and
                the result reports which one was used under ``generator_meta``. Pass it only
                when the metadata sits somewhere unusual. Without metadata the primary-key and
                foreign-key checks have nothing to verify and the time checks observe a
                different table, so the two modes do not give the same verdict.
            datasource: Check this datasource instead of the current one. It must be DuckDB.

        Returns:
            dict: A dictionary with the execution result, containing these keys:
                  - 'success' (int): 1 for success, 0 for failure.
                  - 'error' (Optional[str]): Error message on failure.
                  - 'result' (Optional[dict]): On success, ``datasource``, ``summary``
                    (total/passed/failed/warned/ok) and ``checks`` — every check with its
                    status and a one-line explanation.
        """
        try:
            # QualityChecker runs raw DuckDB queries, so it cannot apply read policies.
            from datus.tools.policy_runtime import PolicyRuntime

            confirmed_datasource = self._resolve_policy_datasource(datasource)
            if PolicyRuntime(self.agent_config).protects_raw_reads(
                self.policy_context, datasource=confirmed_datasource
            ):
                return FuncToolResult(
                    success=0,
                    error="Quality checks require a datasource that can be read without SQL read policies.",
                )
            config: Dict[str, Any] = {}
            if config_path:
                resolved = self._resolve_data_file(config_path)
                if not resolved.resolved.exists():
                    return FuncToolResult(success=0, error=f"File not found: {resolved.display}")
                config = json.loads(resolved.resolved.read_text(encoding="utf-8"))
                if not isinstance(config, dict):
                    return FuncToolResult(
                        success=0,
                        error=f"{resolved.display} must contain a JSON object, not a {type(config).__name__}.",
                    )

            # The assertions are arbitrary SQL from a workspace file and they execute on the
            # connector's raw connection, which is writable and sees neither the read-only gate
            # nor PermissionHooks. Quality assertions are questions about the data, so anything
            # that is not a read is refused here rather than given a writable connection.
            connector = self._get_connector(datasource or "", "")
            offending = []
            for i, a in enumerate(config.get("assertions") or []):
                name = (a or {}).get("name") if isinstance(a, dict) else None
                name = name or f"assertion #{i + 1}"
                sql = (a or {}).get("sql") if isinstance(a, dict) else None
                if not isinstance(sql, str) or not sql.strip():
                    # _validate_read_sql assumes a string; a number or a list would raise and the
                    # caller would see an opaque "Quality check failed" instead of the real cause.
                    offending.append(f"{name}: 'sql' must be a non-empty string")
                    continue
                guard_error = self._reject_unsafe_uploads_sql(sql, confirmed_datasource)
                if guard_error is not None:
                    offending.append(f"{name}: {guard_error.error}")
                    continue
                # The same validator the read path uses. Classifying the statement kind alone is
                # not enough: it looks at the FIRST statement only, so `SELECT 1; DROP TABLE t`
                # reads as a select and the driver then runs both. validate_read_only_sql carries
                # the multi-statement rule that is the actual backstop.
                violation, _ = self._validate_read_sql(sql, connector)
                if violation is not None:
                    offending.append(f"{name}: {violation.error}")
            if offending:
                return FuncToolResult(
                    success=0,
                    error=("Quality assertions must be single read-only queries. " + " | ".join(offending)),
                )

            meta, meta_source = self._generator_meta(meta_path)

            exclusive, refusal = self._duckdb_connection(datasource, "check_datasource_quality")
            if refusal is not None:
                return refusal

            with exclusive() as connection:
                checks = QualityChecker(connection, config, meta).run()

            result: Dict[str, Any] = {
                "datasource": confirmed_datasource or "default",
                "summary": {k: v for k, v in summarize(checks).items() if k not in ("failures", "warnings")},
                "checks": checks,
            }
            # Whether the structural metadata was found decides whether the key checks verify
            # anything at all, so the caller is told which it got rather than having to infer it
            # from a check detail reading "no metadata, skipped".
            result["generator_meta"] = meta_source or "not found - roles and keys were re-inferred"
            drift = self._assertion_drift(resolved.resolved if config_path else None, config)
            if drift:
                result["assertion_drift"] = drift
            # What to do with the verdict, in the tool output rather than only in the skill.
            #
            # ⚠️ "Stop when the check passes" has been stated in skill prose through six measured
            # runs and ignored in every one. The most recent spent 406s after `ok: true` - a whole
            # further gen.py / import / check cycle - polishing generated names, and a run before
            # it kept going for 7 turns past a pass. Whether saying it HERE works is an open
            # question; `plan_datasource` carries its own `next` for the same reason, which is that
            # the model follows tool output more reliably than prose. It is not a mechanical stop:
            # only the caller can end its own loop.
            summary = result["summary"]
            failed = summary.get("failed") or 0
            drift_note = (
                ""
                if not drift
                else (
                    f" NOTE: {len(drift['removed'])} assertion(s) present on the previous run are gone "
                    f"from this one ({', '.join(drift['removed'][:4])}"
                    f"{' ...' if len(drift['removed']) > 4 else ''}). A passing check is only worth the "
                    f"assertions it still contains - put them back, or say in the delivery summary "
                    f"which ones you dropped and why."
                )
            )
            result["next"] = (
                (
                    "Finished. No check failed - write the delivery summary and stop, carrying "
                    "over any WARN details it still reports. Do not "
                    "re-run gen.py, re-import or re-check: the build that passed is the one to "
                    "ship, and a rebuild replaces it with one nothing has verified."
                )
                + drift_note
                if summary.get("ok")
                else (
                    f"{failed} FAIL(s) above. Each one is a defect in the generator profile, not a "
                    f"threshold to relax: correct profile in data/gen.py, re-run it, then "
                    f"import_database_file + check_datasource_quality again. Do not hand-write "
                    f"queries to investigate - the check re-runs for free." + drift_note
                )
            )
            return FuncToolResult(result=result)

        except DataFileError as e:
            return FuncToolResult(success=0, error=str(e))
        except json.JSONDecodeError as e:
            return FuncToolResult(success=0, error=f"{config_path} is not valid JSON: {e}")
        except Exception as e:
            logger.error(f"check_datasource_quality failed: {e}", exc_info=True)
            return FuncToolResult(success=0, error=f"Quality check failed: {e}")

    @connection_scope
    @mcp_tool()
    @tool_contract(access="sql", direct_call=True)
    def execute_sql(
        self,
        sql: str,
        datasource: Optional[str] = "",
        database: Optional[str] = "",
        min_rows: Optional[int] = None,
        max_rows: Optional[int] = None,
    ) -> FuncToolResult:
        """
        Execute one SQL statement per call. Read-only queries (SELECT, SHOW/DESCRIBE, EXPLAIN) return compressed
        query rows. Writes, including DML (INSERT, UPDATE, DELETE) and DDL, require user confirmation and should
        run only when the task explicitly requires them. When available, prefer `list_tables` or `describe_table`
        for table lists and full column metadata over metadata SQL or system catalogs.

        Args:
            sql: A single SQL statement, or a ``.sql`` file path
                (e.g. "sql/session_1/query.sql") to read and execute from the workspace.
            datasource: Optional datasource name for multi-datasource scenarios.
            database: Optional physical database to run against. Required to target a
                specific database of a multi-database datasource (e.g. one file of a
                sqlite/duckdb glob).
            min_rows: Optional minimum acceptable affected row count (DML only).
            max_rows: Optional maximum acceptable affected row count (DML only).

        Returns:
            FuncToolResult: compressed rows for read-only queries, or execution
            metadata for writes/DDL. On failure success=0 with an error message.
        """
        from datus.utils.sql_utils import (
            looks_like_sql_file_ref,
            parse_sql_statement_kind,
            parse_sql_type,
        )

        try:
            # Resolve a ``.sql`` file path up front so type detection inspects the
            # real statement, not the path. The inner methods re-detect the path
            # too, but on resolved SQL the check is a no-op. The permission gate
            # resolves the same file via the shared helper so a read-only .sql
            # file auto-allows instead of prompting. A .sql file must contain a
            # single statement; the downstream read/write/DDL paths each reject
            # multi-statement input.
            sql_stripped = sql.strip()
            if looks_like_sql_file_ref(sql_stripped):
                sql = self._read_sql_from_file(sql_stripped)

            guard_error = self._reject_unsafe_uploads_sql(sql, datasource)
            if guard_error is not None:
                return guard_error

            connector = self._get_connector(datasource, database, defer_query_connect=True)
            analysis_error = self._validate_adapter_sql_analysis(sql, connector)
            if analysis_error is not None:
                return analysis_error
            sql_type = parse_sql_type(sql, connector.dialect)

            query_timeout_seconds = _sql_query_timeout.get()
            if query_timeout_seconds is not None:
                if sql_type != SQLType.SELECT:
                    return FuncToolResult(
                        success=0, error="timeout is only available for SELECT. SQL was not executed."
                    )
                if getattr(connector, "supports_query_timeout_override", False) is not True:
                    return FuncToolResult(
                        success=0,
                        error="This datasource does not support a per-query timeout. Omit timeout to use its defaults. "
                        "SQL was not executed.",
                    )
                return self.read_query(
                    sql,
                    datasource=datasource,
                    database=database,
                    query_timeout_seconds=query_timeout_seconds,
                    preview_row_threshold=SQL_PREVIEW_ROW_THRESHOLD,
                    preview_token_threshold=SQL_PREVIEW_TOKEN_THRESHOLD,
                )
            if sql_type in (SQLType.SELECT, SQLType.METADATA_SHOW, SQLType.EXPLAIN):
                return self.read_query(
                    sql,
                    datasource=datasource,
                    database=database,
                    preview_row_threshold=SQL_PREVIEW_ROW_THRESHOLD,
                    preview_token_threshold=SQL_PREVIEW_TOKEN_THRESHOLD,
                )
            refusal = self._refuse_write_if_read_only(
                "execute_sql",
                datasource=datasource,
                sql_type=sql_type,
                # The permission layer's finer classification, so the audit line
                # says `drop` rather than a `ddl` that also covers CREATE.
                statement_kind=parse_sql_statement_kind(sql, connector.dialect),
                error=(
                    "This agent is read-only: only SELECT/SHOW/DESCRIBE/EXPLAIN "
                    "statements are allowed through execute_sql."
                ),
            )
            if refusal:
                return refusal

            if sql_type in (SQLType.INSERT, SQLType.UPDATE, SQLType.DELETE):
                return self.execute_write(
                    sql,
                    datasource=datasource,
                    database=database,
                    min_rows=min_rows,
                    max_rows=max_rows,
                )
            # Any other statement — DDL (CREATE/ALTER/DROP, CREATE DATABASE, ...),
            # MERGE, or engine-specific commands. The permission layer has already
            # gated non-read SQL behind confirmation, so execute it generically
            # rather than rejecting it by sub-type. Only multi-statement scripts
            # are refused (one statement per call).
            return self.execute_ddl(sql, datasource=datasource, database=database)
        except Exception as e:
            return FuncToolResult(success=0, error=str(e))

    @connection_scope
    def read_query(
        self,
        sql: str,
        datasource: Optional[str] = "",
        database: Optional[str] = "",
        *,
        compress: bool = True,
        query_timeout_seconds: int | None = None,
        preview_row_threshold: Optional[int] = None,
        preview_token_threshold: Optional[int] = None,
    ) -> FuncToolResult:
        """
        Execute a read-only SQL query and return the result rows (optionally compressed).

        Internal read path used by :meth:`execute_sql` and by Python callers
        (e.g. reference-template execution). Not exposed to the LLM as its own tool.

        Only SELECT, SHOW/DESCRIBE, and EXPLAIN statements are allowed.
        DML (INSERT/UPDATE/DELETE) and DDL (CREATE/ALTER/DROP) are rejected.

        Args:
            sql: Read-only SQL text (SELECT, SHOW, DESCRIBE, EXPLAIN), or a .sql file path
                 (e.g. "sql/session_1/query.sql") to read and execute from the workspace.
            datasource: Optional datasource name for multi-datasource scenarios.
            database: Optional physical database to run against. Required to target a specific
                database of a multi-database datasource (e.g. one file of a sqlite/duckdb glob).
            compress: Compress rows for presentation. Internal result comparisons use False;
                read policies still apply, but transformed results cannot serve as a
                complete calculation reference and are refused.
            preview_row_threshold: Optional row threshold for this compressed preview.
            preview_token_threshold: Optional token threshold for this compressed preview.

        Returns:
            FuncToolResult with result=self.compressor.compress(rows) when successful. On failure success=0 with the
            underlying error message from the connector.
        """
        from datus.utils.sql_utils import looks_like_sql_file_ref

        try:
            # Support SQL file path: if sql is a simple path ending with .sql, read from file
            sql_stripped = sql.strip()
            if looks_like_sql_file_ref(sql_stripped):
                sql = self._read_sql_from_file(sql_stripped)

            connector = self._get_connector(datasource, database, defer_query_connect=True)
            with mcp_step("sql.validate") as span:
                validation_error, sql_type = self._validate_read_sql(sql, connector)
                if validation_error:
                    mark_failure(span, "validation_failed")
                    return validation_error

            # Resolved rather than the raw argument: the refusal logs resolve it
            # too, and an operator correlating a session on ``datasource`` cannot
            # do it if the same source appears as "default" on one line and by
            # name on the next.
            logger.debug(
                "read_query",
                sql_type=sql_type.value,
                datasource=self._resolve_effective_datasource(datasource),
            )
            result_format = "arrow" if connector.dialect == "snowflake" else "list"
            result = self.execute_read_enforced(
                sql,
                connector,
                datasource=datasource,
                result_format=result_format,
                require_unmodified=not compress,
                query_timeout_seconds=query_timeout_seconds,
            )
            if result.success:
                rows = result.sql_return
                if compress:
                    preview_options = {}
                    if preview_row_threshold is not None:
                        preview_options["row_threshold"] = preview_row_threshold
                    if preview_token_threshold is not None:
                        preview_options["token_threshold"] = preview_token_threshold
                    with mcp_step("result.compress"):
                        rows = self.compressor.compress(rows, **preview_options)
                context = self.execution_context(connector, datasource)
                if sql_type == SQLType.SELECT and compress and preview_row_threshold is not None:
                    count = rows.get("original_rows") if isinstance(rows, dict) else None
                    return QueryToolResult(result=rows, execution_context=context, row_count=count)
                return FuncToolResult(result=rows, execution_context=context)
            error_code = getattr(result, "error_code", None)
            if error_code == ErrorCode.DB_EXECUTION_TIMEOUT.code:
                state = _sql_tool_state.get()
                if state is not None:
                    state.timed_out = True
            error = result.error
            # Some connectors serialize the DB error code only in the message.
            connection_timeout = ErrorCode.DB_CONNECTION_TIMEOUT.code
            if error_code == connection_timeout or (
                isinstance(error, str) and error.startswith(f"error_code={connection_timeout},")
            ):
                error = (
                    f"{error or 'The database connection timed out.'} "
                    "Avoid immediately resubmitting the same SQL on the same connection. "
                    "Check the datasource or try a smaller read when it can answer the question. "
                    "The result is unverified until a query succeeds."
                )
            return FuncToolResult(success=0, error=error)
        except Exception as e:
            return FuncToolResult(success=0, error=str(e))

    def execute_read_enforced(
        self,
        sql: str,
        connector: BaseSqlConnector,
        *,
        datasource: Optional[str] = "",
        result_format: str = "list",
        policy_context: Optional[Dict[str, Any]] = None,
        require_unmodified: bool = False,
        query_timeout_seconds: int | None = None,
    ) -> ExecuteSQLResult:
        """Run a read-only query through the shared read guardrails.

        Single enforcement path for every read that hits the DB directly: the
        LLM ``read_query`` path plus the report/dashboard artifact save paths
        and dashboard view-time re-execution. Rejects multi-statement input and
        applies configured policy runtimes (rewrites / denials) before
        the statement reaches the engine, then returns the
        ``ExecuteSQLResult`` after result policies have run. Without this,
        artifact query execution bypassed policy enforcement
        and could hand the engine an unbounded statement (e.g. a cross-join
        cartesian product that OOM-killed the DB backend).
        """
        from datus.tools.policy_runtime import PolicyRuntime
        from datus.utils.sql_utils import validate_impersonation_sql

        try:
            effective_datasource = self._resolve_policy_datasource(datasource, connector=connector)
            identity = self._resolve_impersonation(datasource, connector)
            runtime = PolicyRuntime(self.agent_config)
            if identity is not None:
                validate_impersonation_sql(sql, connector.dialect)
            sql_policy = identity is not None and "sql-policy" in runtime.runtime_names
            with adapter_impersonation_scope(connector, identity, sql_policy=sql_policy):
                return self._execute_read_in_scope(
                    sql,
                    connector,
                    effective_datasource,
                    runtime,
                    result_format,
                    policy_context,
                    require_unmodified,
                    query_timeout_seconds,
                    impersonating=identity is not None,
                )
        except DatusException as exc:
            return ExecuteSQLResult(
                success=False, error=self._policy_error_text(exc), error_code=exc.code.code, sql_query=sql
            )

    def _execute_read_in_scope(
        self,
        sql,
        connector,
        effective_datasource,
        runtime,
        result_format,
        policy_context,
        require_unmodified,
        query_timeout_seconds,
        *,
        impersonating: bool,
    ) -> ExecuteSQLResult:
        from datus.tools.read_observer import ReadObservation, notify_read
        from datus.utils.sql_utils import validate_impersonation_sql

        validation_error, _ = self._validate_read_sql(sql, connector)
        if validation_error:
            return ExecuteSQLResult(success=False, error=validation_error.error, sql_query=sql)
        try:
            effective_policy_context = self.policy_context if policy_context is None else policy_context
            notify_read(
                ReadObservation(
                    phase="before_sql",
                    agent_config=self.agent_config,
                    policy_context=effective_policy_context,
                    datasource=effective_datasource,
                    sql=sql,
                    runtime_names=runtime.runtime_names,
                    datasource_configs=getattr(self._db_manager, "_db_configs", None),
                )
            )
            with mcp_step("sql.policy"):
                decision = runtime.before_sql_read(
                    sql,
                    datasource=effective_datasource,
                    dialect=connector.dialect,
                    connector=connector,
                    policy_context=effective_policy_context,
                )
                if not decision.allowed:
                    raise DatusException(
                        ErrorCode.POLICY_DENIED,
                        message=decision.reason or "Policy denied the query",
                    )
            enforced_sql = decision.sql if decision.sql is not None else sql
            if decision.applied_policies:
                logger.info(
                    "Applied pre-read policies",
                    policies=decision.applied_policies,
                    datasource=effective_datasource,
                )
        except DatusException as exc:
            return ExecuteSQLResult(
                success=False,
                error=self._policy_error_text(exc),
                error_code=exc.code.code,
                sql_query=sql,
            )
        if enforced_sql != sql:
            if require_unmodified:
                return ExecuteSQLResult(
                    success=False,
                    error="Read policy rewrote the reference SQL; complete calculation verification is unavailable.",
                    sql_query=enforced_sql,
                )
            # A policy rewrite (e.g. an injected LIMIT) must still be a single
            # read-only statement — re-validate so it can't smuggle in DML/DDL.
            if impersonating:
                validate_impersonation_sql(enforced_sql, connector.dialect)
            validation_error, _ = self._validate_read_sql(enforced_sql, connector)
            if validation_error:
                return ExecuteSQLResult(success=False, error=validation_error.error, sql_query=enforced_sql)
        verifier = getattr(decision, "verify_context", None)
        if verifier is not None:
            try:
                verifier()
            except Exception as exc:
                return ExecuteSQLResult(
                    success=False, error=f"SQL policy context changed: {exc}", sql_query=enforced_sql
                )
        logger.debug(
            "sql.execute",
            datasource=effective_datasource,
            dialect=connector.dialect,
            sql=enforced_sql,
        )
        # CSV and empty row lists lose database type/schema information. Fetch
        # typed rows once and preserve it for batch-only policy enforcement.
        typed_policy_result = (
            result_format in {"csv", "pandas", "list"}
            and getattr(runtime, "has_batch_only_result_hooks", False) is True
        )
        query_options = {} if query_timeout_seconds is None else {"query_timeout_seconds": query_timeout_seconds}
        state = _sql_tool_state.get()
        if state is not None:
            if state.deadline_monotonic - time.monotonic() <= 0:
                return ExecuteSQLResult(
                    success=False,
                    error="SQL tool deadline expired before query execution.",
                    error_code=ErrorCode.DB_EXECUTION_TIMEOUT.code,
                    sql_query=enforced_sql,
                )
            if getattr(connector, "supports_read_query_timeout", False) is True:
                query_options["query_deadline_monotonic"] = state.deadline_monotonic
        with mcp_step(
            "db.query", attributes={"db.system.name": connector.dialect, "datus.datasource": effective_datasource}
        ) as span:
            result = connector.execute_query(
                enforced_sql, result_format="arrow" if typed_policy_result else result_format, **query_options
            )
            record_result(span, result)
        if not result.success:
            return result
        try:
            policy_options = {}
            if typed_policy_result:
                import pyarrow as pa

                if not isinstance(result.sql_return, pa.Table):
                    raise DatusException(
                        ErrorCode.TOOL_INVALID_INPUT, message="Batch-only result policies require typed Arrow results"
                    )
                if result_format == "list":
                    # Whole-result hooks keep their ordinary row-list input.
                    # An empty list still carries its database schema to batch hooks.
                    policy_options["batch_schema"] = result.sql_return.schema
                    result.sql_return = result.sql_return.to_pylist()
            with mcp_step("sql.result_policy"):
                result_decision = runtime.after_read_result(
                    result.sql_return,
                    sql=enforced_sql,
                    datasource=effective_datasource,
                    dialect=connector.dialect,
                    policy_context=effective_policy_context,
                    **policy_options,
                )
                if not result_decision.allowed:
                    raise DatusException(
                        ErrorCode.POLICY_DENIED,
                        message=result_decision.reason or "Policy denied the query result",
                    )
            if require_unmodified and (
                result_decision.applied_policies or result_decision.result is not result.sql_return
            ):
                return ExecuteSQLResult(
                    success=False,
                    error="Read policy transformed the reference result; complete calculation verification is unavailable.",
                    sql_query=enforced_sql,
                )
            if result_decision.result is not result.sql_return:
                column_names = getattr(result_decision, "column_names", None) if result_format == "list" else None
                if column_names is not None and not hasattr(result, "column_names"):
                    result = ExecuteSQLResult.model_validate(result, from_attributes=True)
                if hasattr(result, "column_names"):
                    result.column_names = column_names
            result.sql_return = result_decision.result
            if typed_policy_result and result_format in {"csv", "pandas"}:
                import pandas as pd
                import pyarrow as pa

                if not isinstance(result.sql_return, pa.Table):
                    raise DatusException(
                        ErrorCode.TOOL_INVALID_INPUT,
                        message="Batch-only result policies must return an Arrow table before serialization",
                    )
                # Nullable integer IDs must not pass through pandas float64.
                frame = result.sql_return.to_pandas(types_mapper=pd.ArrowDtype)
                result.sql_return = frame.to_csv(index=False) if result_format == "csv" else frame
            if typed_policy_result:
                if result_format == "list" and isinstance(result.sql_return, pa.Table):
                    result.sql_return = result.sql_return.to_pylist()
                result.result_format = result_format
            if result_decision.applied_policies:
                logger.info(
                    "Applied result policies",
                    policies=result_decision.applied_policies,
                    datasource=effective_datasource,
                )
            notify_read(
                ReadObservation(
                    phase="after_sql",
                    agent_config=self.agent_config,
                    policy_context=effective_policy_context,
                    datasource=effective_datasource,
                    sql=enforced_sql,
                    applied_policy_ids=tuple(decision.applied_policies + result_decision.applied_policies),
                    runtime_names=runtime.runtime_names,
                    datasource_configs=getattr(self._db_manager, "_db_configs", None),
                )
            )
            return result
        except DatusException as exc:
            return ExecuteSQLResult(
                success=False,
                error=self._policy_error_text(exc),
                error_code=exc.code.code,
                sql_query=enforced_sql,
            )

    @staticmethod
    def _policy_error_text(exc: DatusException) -> str:
        """What to put in ``error`` for a failure that reached the caller.

        A policy refusal is already a sentence written for whoever is reading
        it — SaaS composes it from the attribute they are missing — so it goes
        out without the ``error_code=`` prefix that would otherwise be the
        first thing they see. Everything else keeps the prefixed form the logs
        and the existing callers expect.
        """
        return exc.detail if exc.code is ErrorCode.POLICY_DENIED else str(exc)

    def guard_estimated_rows(
        self,
        sql: str,
        connector: BaseSqlConnector,
    ) -> Optional[FuncToolResult]:
        """Reject a query whose EXPLAIN row estimate exceeds ``MAX_ESTIMATED_ROWS``.

        Runs ``EXPLAIN <sql>`` (planning only — the statement never executes),
        parses the optimizer's cardinality estimate, and returns a failure
        ``FuncToolResult`` (with an actionable rewrite message for the LLM) when
        it blows past the ceiling. Returns ``None`` to let the query proceed.

        Fail-open: EXPLAIN being unsupported / erroring / unparseable all yield
        ``None`` — the guard only ever blocks on a *confident* oversize estimate,
        never on its own inability to measure.
        """
        from datus.tools.sql_guard import MAX_ESTIMATED_ROWS, build_oversize_message, estimate_rows_from_explain

        # Reject multi-statement / non-read input before it reaches the engine
        # inside ``EXPLAIN <sql>``. Callers only prefix-check with
        # ``_looks_like_select``, which passes ``SELECT 1; DROP TABLE t`` — and a
        # driver that splits statements would run the DROP as part of the EXPLAIN.
        validation_error, _ = self._validate_read_sql(sql, connector)
        if validation_error:
            return validation_error

        try:
            source = self._connector_datasources.get(id(connector))
            identity = self._resolve_impersonation(source, connector)
        except DatusException as exc:
            return FuncToolResult(success=0, error=str(exc))

        try:
            if identity is not None:
                from datus.utils.sql_utils import validate_impersonation_sql

                validate_impersonation_sql(f"EXPLAIN {sql}", connector.dialect)
            with adapter_impersonation_scope(connector, identity):
                explain_result = connector.execute_query(f"EXPLAIN {sql}", result_format="list")
        except Exception as exc:
            if identity is not None and isinstance(exc, DatusException) and exc.code is ErrorCode.DB_PERMISSION_DENIED:
                return FuncToolResult(success=0, error=str(exc))
            logger.debug("sql_guard EXPLAIN failed; allowing query", error=str(exc), dialect=connector.dialect)
            return None
        if not getattr(explain_result, "success", False):
            return None

        estimated = estimate_rows_from_explain(connector.dialect, explain_result.sql_return or [])
        if estimated is None or estimated <= MAX_ESTIMATED_ROWS:
            return None

        logger.warning(
            "sql_guard rejected oversized query",
            estimated_rows=estimated,
            threshold=MAX_ESTIMATED_ROWS,
            dialect=connector.dialect,
        )
        return FuncToolResult(success=0, error=build_oversize_message(estimated, MAX_ESTIMATED_ROWS))

    def _impersonation_config(self, source: str):
        config = configured_datasource(getattr(self, "agent_config", None), source)
        if config is None and isinstance(getattr(self._db_manager, "_db_configs", None), dict):
            config = self._db_manager.datasource_config(source)
        return config

    def _uses_impersonation(self, datasource: Optional[str]) -> bool:
        source = (datasource if self._db_manager is not None else None) or self._default_datasource
        return datasource_uses_impersonation(self._impersonation_config(source), source, current_db_impersonation())

    def _resolve_impersonation(self, datasource, connector=None):
        source = self._resolve_policy_datasource(datasource, connector=connector) or self._default_datasource
        config = self._impersonation_config(source)
        manager_configs = getattr(self._db_manager, "_db_configs", None)
        if isinstance(manager_configs, dict) and manager_configs.get(source) is config:
            identity = self._db_manager.resolve_impersonation(source)
        else:
            identity = resolve_datasource_impersonation(config, source, current_db_impersonation())
        if (
            identity is not None
            and connector is not None
            and self._dialect_name(connector.dialect) != self._config_skill_dialect(config)
        ):
            raise impersonation_refusal("the connector dialect does not match the selected datasource")
        return identity

    def _metadata_impersonation_scope(self, datasource, connector):
        return adapter_impersonation_scope(connector, self._resolve_impersonation(datasource, connector))

    def _resolve_policy_datasource(
        self, datasource: Optional[str], *, connector: Optional[BaseSqlConnector] = None
    ) -> Optional[str]:
        """Return the configured identity selected by connector routing."""
        if self._db_manager is None:
            if connector is None:
                connector = self._primary_connector
            return self._connector_datasources.get(id(connector))
        source = datasource or self._default_datasource
        if connector is not None and self._connector_datasources.get(id(connector), source) != source:
            raise DatusException(ErrorCode.POLICY_DENIED, message="Datasource does not match the routed connector")
        if source not in self._datasources:
            raise DatusException(ErrorCode.POLICY_DENIED, message=f"Cannot confirm datasource {source!r}")
        return source

    def _write_read_policy_error(
        self, sql: str, connector: BaseSqlConnector, datasource: Optional[str]
    ) -> Optional[str]:
        from datus.tools.policy_runtime import write_read_policy_error

        return write_read_policy_error(
            sql,
            dialect=connector.dialect,
            agent_config=self.agent_config,
            policy_context=self.policy_context,
            datasource=self._resolve_policy_datasource(datasource),
        )

    def _resolve_effective_datasource(self, datasource: Optional[str]) -> str:
        """Display label for logs and artifacts; policy checks require the confirmed identity."""
        if self._db_manager is None:
            services = getattr(self.agent_config, "services", None)
            source = self._default_datasource or getattr(services, "default_datasource", None)
            return source if isinstance(source, str) and source.strip() else "default"
        return self._resolve_policy_datasource(datasource) or "default"

    @staticmethod
    def _validate_adapter_sql_analysis(sql: str, connector: BaseSqlConnector) -> Optional[FuncToolResult]:
        """Reject unverified adapter SQL before any read/write/DDL dispatch."""
        from datus.utils.sql_utils import validate_adapter_sql_analysis

        try:
            validate_adapter_sql_analysis(sql, connector.dialect)
        except ValueError as error:
            return FuncToolResult(success=0, error=str(error))
        return None

    def _validate_read_sql(self, sql: str, connector: BaseSqlConnector) -> tuple[Optional[FuncToolResult], SQLType]:
        """Return read and scope validation failures with the detected SQL type."""
        from datus.utils.sql_utils import (
            READ_ONLY_MULTI_STATEMENT,
            READ_ONLY_NON_READ,
            READ_ONLY_WRITABLE_PRAGMA,
            validate_read_only_sql,
        )

        analysis_error = self._validate_adapter_sql_analysis(sql, connector)
        if analysis_error is not None:
            return analysis_error, SQLType.UNKNOWN
        violation, sql_type = validate_read_only_sql(sql, connector.dialect)
        if violation:
            error = {
                READ_ONLY_MULTI_STATEMENT: "Multi-statement SQL is not allowed. Please submit one query at a time.",
                READ_ONLY_NON_READ: (
                    f"Only read-only queries (SELECT, SHOW, DESCRIBE, EXPLAIN) are allowed. "
                    f"Detected SQL type: {sql_type.value}"
                ),
                READ_ONLY_WRITABLE_PRAGMA: "Writable PRAGMA statements are not allowed in read-only mode.",
            }[violation]
            # Logged for the same reason as the write-path refusals, and this
            # branch matters more than it looks: ``parse_sql_type`` classifies
            # only the FIRST statement, so ``SELECT 1; DROP TABLE t`` reaches
            # here as a SELECT and is refused by the multi-statement rule rather
            # than by the read-only gate. Without this line the sneakiest input
            # in the set would be the one that left no audit trail, while a
            # plain DROP TABLE was recorded.
            #
            # ``rule`` rather than ``source``: these refusals hold regardless of
            # ``sql_read_only``, so labelling them "deployment" would overstate
            # what the switch is doing. The violation code is the value, so an
            # operator can aggregate on it without parsing prose.
            logger.warning(
                "read_query rejected by statement-shape rules",
                sql_type=sql_type.value,
                datasource=self._resolve_effective_datasource(None),
                sub_agent=self.sub_agent_name or "",
                rule=violation,
            )
            return FuncToolResult(success=0, error=error), sql_type

        try:
            out_of_scope = self._check_sql_table_scope(sql, connector)
        except (ValueError, DatusException) as error:
            return FuncToolResult(success=0, error=str(error)), sql_type
        if out_of_scope:
            return (
                FuncToolResult(
                    success=0,
                    error=f"Query references tables outside scoped context: {', '.join(out_of_scope)}",
                ),
                sql_type,
            )
        return None, sql_type

    @tool_contract(access="read", direct_call=False)
    @connection_scope
    def get_table_ddl(
        self,
        table_name: str,
        catalog: Optional[str] = "",
        database: Optional[str] = "",
        schema_name: Optional[str] = "",
        datasource: Optional[str] = "",
    ) -> FuncToolResult:
        """
        Return the connector's DDL definition for the requested table.

        Use this when the agent needs a full CREATE statement (e.g. for semantic modelling or schema verification).

        Args:
            table_name: Target table identifier (supports partial qualification).
            catalog: Optional catalog override.
            database: Optional database override.
            schema_name: Optional schema override.
            datasource: Optional datasource to route the query to. Defaults to the current datasource.

        Returns:
            FuncToolResult with result dict containing keys:
                identifier, catalog_name, database_name, schema_name, table_name, table_type, definition.
            Scoped-context mismatches or connector failures surface as success=0 with an explanatory message.
        """
        try:
            catalog, database, schema_name = self._normalize_namespace_args(
                catalog,
                database,
                schema_name,
                datasource,
            )
            connector = self._get_connector(datasource, database)
            coordinate = self._build_table_coordinate(
                raw_name=table_name,
                catalog=catalog,
                database=database,
                schema=schema_name,
                connector=connector,
            )
            if not self._table_matches_scope(coordinate, connector):
                return FuncToolResult(
                    success=0,
                    error=f"Table '{table_name}' is outside the scoped context.",
                )
            # Get tables with DDL
            connector = self._get_connector(datasource, coordinate.database)
            with self._metadata_inspection(datasource, connector, coordinate) as policy:
                tables_with_ddl = connector.get_tables_with_ddl(
                    catalog_name=coordinate.catalog,
                    database_name=coordinate.database,
                    schema_name=coordinate.schema,
                    tables=[coordinate.table],
                )
                if policy and tables_with_ddl:
                    self._check_ddl_result(policy, connector, coordinate, tables_with_ddl)

            if not tables_with_ddl:
                return FuncToolResult(success=0, error=f"Table '{table_name}' not found or no DDL available")

            # Return the first (and only) table's DDL
            table_info = tables_with_ddl[0]
            if self._uses_impersonation(datasource):
                table_info = {
                    key: value
                    for key, value in table_info.items()
                    if key not in {"sample_rows", "sample_data", "sample_values"}
                }
            return FuncToolResult(result=table_info)

        except Exception as e:
            return FuncToolResult(success=0, error=str(e))

    # Regex matching allowed DDL statement prefixes
    @tool_contract(access="write", direct_call=False)
    @connection_scope
    def execute_ddl(self, sql: str, datasource: Optional[str] = "", database: Optional[str] = "") -> FuncToolResult:
        """
        Execute a single non-read, non-DML SQL statement (the generic write path).

        CAUTION: This modifies the database. Only use when explicitly instructed.
        Handles DDL (CREATE/ALTER/DROP TABLE/VIEW, CREATE/DROP SCHEMA or DATABASE,
        CTAS), as well as other non-query statements (TRUNCATE, MERGE, GRANT,
        CREATE INDEX, engine-specific commands). Statement-type permission gating
        lives in ``PermissionHooks._handle_sql_permission``; this method does not
        re-gate by sub-type. Read-only and INSERT/UPDATE/DELETE statements have
        dedicated paths and are rejected here.

        Args:
            sql: DDL SQL statement to execute
            datasource: Optional datasource name for multi-datasource scenarios.

        Returns:
            Execution result with success status
        """
        from datus.utils.sql_utils import _first_statement, parse_sql_type, strip_sql_comments

        # Reachable directly, not only via the ``execute_sql`` dispatch that
        # already gated: gen_job-style callers and host code hold the tool
        # itself. Gate before parsing so a hardened deployment refuses on
        # posture, never on statement shape.
        refusal = self._refuse_write_if_read_only("execute_ddl", datasource=datasource)
        if refusal:
            return refusal

        # Validate: strip comments, reject multi-statement SQL
        cleaned = strip_sql_comments(sql).strip().rstrip(";").strip()
        if not cleaned:
            return FuncToolResult(success=0, error="Empty SQL statement")

        # Use the quote-aware parser, not a raw ``";" in cleaned`` check, so a
        # single statement with a semicolon inside a string literal or quoted
        # identifier (e.g. ``COMMENT ON ... IS 'a;b'``) is not falsely rejected.
        if _first_statement(cleaned) != cleaned:
            return FuncToolResult(
                success=0,
                error="Multi-statement SQL is not allowed. Please submit one statement at a time.",
            )

        connector = self._get_connector(datasource, database)

        # Generic non-query execution path. There is NO sub-type allow-list:
        # once the permission layer has approved a non-read statement, run it
        # (CREATE/ALTER/DROP, CREATE DATABASE, TRUNCATE, MERGE, GRANT, ...). The
        # only guard is defense-in-depth: read-only and DML statements have
        # dedicated paths (read_query / execute_write) and must not land here.
        analysis_error = self._validate_adapter_sql_analysis(cleaned, connector)
        if analysis_error is not None:
            return analysis_error
        stmt_type = parse_sql_type(cleaned, connector.dialect)
        if stmt_type in (SQLType.SELECT, SQLType.METADATA_SHOW, SQLType.EXPLAIN):
            return FuncToolResult(
                success=0,
                error="Read-only statements (SELECT/SHOW/DESCRIBE/EXPLAIN) must run through the read path.",
            )
        if stmt_type in (SQLType.INSERT, SQLType.UPDATE, SQLType.DELETE):
            return FuncToolResult(
                success=0,
                error="DML statements (INSERT/UPDATE/DELETE) must run through the write path.",
            )

        try:
            policy_error = self._write_read_policy_error(cleaned, connector, datasource)
            if policy_error:
                return FuncToolResult(success=0, error=policy_error)
            out_of_scope = self._check_sql_table_scope(cleaned, connector)
        except (DatusException, ValueError) as error:
            return FuncToolResult(success=0, error=str(error))
        if out_of_scope:
            return FuncToolResult(
                success=0,
                error=f"Statement references tables outside scoped context: {', '.join(out_of_scope)}",
            )

        if not hasattr(connector, "execute_ddl"):
            return FuncToolResult(success=0, error="Current database connector does not support DDL operations")
        try:
            with mcp_step("db.ddl") as span:
                result = connector.execute_ddl(cleaned)
                record_result(span, result)
            if result.success:
                # Commit to release locks (critical for SQLAlchemy-based connectors)
                if hasattr(connector, "connection") and hasattr(connector.connection, "commit"):
                    connector.connection.commit()
                from datus.validation.target_extractor import extract_ddl_target

                effective_ds = datasource or self._default_datasource
                target = extract_ddl_target(
                    cleaned,
                    effective_ds,
                    active_database=self._active_database_of(connector),
                    dialect=getattr(connector, "dialect", ""),
                )
                result_payload: Dict[str, Any] = {
                    "message": "DDL executed successfully",
                    "sql": cleaned,
                    "datasource": effective_ds,
                }
                if target is not None:
                    result_payload["deliverable_target"] = target.model_dump(by_alias=True, exclude_none=True)
                return FuncToolResult(
                    result=result_payload, execution_context=self.execution_context(connector, datasource)
                )
            else:
                return FuncToolResult(success=0, error=result.error)
        except Exception as e:
            return FuncToolResult(success=0, error=f"DDL execution failed: {str(e)}")

    @connection_scope
    def execute_write(
        self,
        sql: str,
        datasource: Optional[str] = "",
        database: Optional[str] = "",
        min_rows: Optional[int] = None,
        max_rows: Optional[int] = None,
        dry_run: bool = False,
    ) -> FuncToolResult:
        """
        Execute a single write statement against the current database connection.

        Supported statements: INSERT, UPDATE, DELETE.
        Multi-statement SQL, read-only queries, DDL, and MERGE are rejected.

        Args:
            sql: Write SQL statement to execute, or a .sql file path.
            datasource: Optional datasource name for multi-datasource scenarios.
            min_rows: Optional minimum acceptable affected row count.
                Checked after the write is committed; violation returns success=0
                but the write is NOT rolled back.
            max_rows: Optional maximum acceptable affected row count.
                Checked after the write is committed; violation returns success=0
                but the write is NOT rolled back.
            dry_run: Reserved for future transactional preview support. Currently unsupported.

        Returns:
            FuncToolResult with execution metadata when successful.
        """
        from datus.utils.sql_utils import (
            _first_statement,
            looks_like_sql_file_ref,
            parse_sql_type,
            strip_sql_comments,
        )

        if dry_run:
            return FuncToolResult(
                success=0,
                error="dry_run is not supported yet for execute_write. Use dry_run=False.",
            )

        # Same reasoning as ``execute_ddl``: ``execute_sql`` has already gated by
        # the time it dispatches here, but this method is also callable directly.
        refusal = self._refuse_write_if_read_only("execute_write", datasource=datasource)
        if refusal:
            return refusal

        try:
            sql_stripped = sql.strip()
            if looks_like_sql_file_ref(sql_stripped):
                sql = self._read_sql_from_file(sql_stripped)

            cleaned = strip_sql_comments(sql).strip()
            normalized_sql = cleaned.rstrip(";").strip()
            if not normalized_sql:
                return FuncToolResult(success=0, error="Empty SQL statement")

            if _first_statement(normalized_sql) != normalized_sql:
                return FuncToolResult(
                    success=0,
                    error="Multi-statement SQL is not allowed. Please submit one write statement at a time.",
                )

            connector = self._get_connector(datasource, database)
            sql_type = parse_sql_type(normalized_sql, connector.dialect)
            if sql_type == SQLType.MERGE:
                return FuncToolResult(
                    success=0,
                    error="MERGE statements are not supported by execute_write yet.",
                )

            allowed_sql_types = {SQLType.INSERT, SQLType.UPDATE, SQLType.DELETE}
            if sql_type not in allowed_sql_types:
                return FuncToolResult(
                    success=0,
                    error=(
                        "Only single-statement writes (INSERT, UPDATE, DELETE) are allowed. "
                        f"Detected SQL type: {sql_type.value}"
                    ),
                )

            policy_error = self._write_read_policy_error(normalized_sql, connector, datasource)
            if policy_error:
                return FuncToolResult(success=0, error=policy_error)
            out_of_scope = self._check_sql_table_scope(normalized_sql, connector)
            if out_of_scope:
                return FuncToolResult(
                    success=0,
                    error=f"Write statement references tables outside scoped context: {', '.join(out_of_scope)}",
                )

            method_name = {
                SQLType.INSERT: "execute_insert",
                SQLType.UPDATE: "execute_update",
                SQLType.DELETE: "execute_delete",
            }[sql_type]

            if not hasattr(connector, method_name):
                return FuncToolResult(
                    success=0,
                    error=f"Current database connector does not support {sql_type.value.upper()} operations",
                )

            with mcp_step("db.write") as span:
                result = getattr(connector, method_name)(normalized_sql)
                record_result(span, result)
            if not result.success:
                return FuncToolResult(success=0, error=result.error)

            # Commit to release locks (critical for SQLAlchemy-based connectors)
            if hasattr(connector, "connection") and hasattr(connector.connection, "commit"):
                connector.connection.commit()

            row_count = getattr(result, "row_count", None)
            if (min_rows is not None or max_rows is not None) and row_count is None:
                return FuncToolResult(
                    success=0,
                    error="Connector did not report row_count but min_rows/max_rows was requested. "
                    "Cannot verify the safety bound. Note: the write has already been committed.",
                )
            if min_rows is not None and row_count is not None and row_count < min_rows:
                return FuncToolResult(
                    success=0,
                    error=f"Write affected {row_count} rows, below min_rows={min_rows}. "
                    "Note: the write has already been committed.",
                )
            if max_rows is not None and row_count is not None and row_count > max_rows:
                return FuncToolResult(
                    success=0,
                    error=f"Write affected {row_count} rows, above max_rows={max_rows}. "
                    "Note: the write has already been committed.",
                )

            from datus.validation.target_extractor import extract_dml_target

            effective_ds = datasource or self._default_datasource
            target = extract_dml_target(
                normalized_sql,
                effective_ds,
                active_database=self._active_database_of(connector),
                dialect=getattr(connector, "dialect", ""),
            )
            result_payload: Dict[str, Any] = {
                "message": "Write executed successfully",
                "sql": normalized_sql,
                "sql_type": sql_type.value,
                "row_count": row_count,
                "datasource": effective_ds,
                "dry_run": dry_run,
            }
            if target is not None:
                if row_count is not None:
                    target = target.model_copy(update={"rows_affected": row_count})
                result_payload["deliverable_target"] = target.model_dump(by_alias=True, exclude_none=True)
            return FuncToolResult(
                result=result_payload, execution_context=self.execution_context(connector, datasource)
            )
        except Exception as e:
            return FuncToolResult(success=0, error=f"Write execution failed: {str(e)}")

    _TRANSFER_MAX_ROWS = 1_000_000
    _TRANSFER_MAX_BATCH_ROWS = 10_000
    _TRANSFER_MAX_SQL_BYTES = 1024 * 1024

    def _transfer_insert_batches(self, df, target_table: str, dialect: str, batch_size: int):
        """Render the existing INSERT format, refusing oversized statements."""
        columns = ", ".join(self._quote_column_identifier(column, dialect) for column in df.columns)
        prefix = f"INSERT INTO {target_table} ({columns}) VALUES "
        for start in range(0, len(df), batch_size):
            rows = []
            size = len(prefix.encode("utf-8"))
            for _, row in df.iloc[start : start + batch_size].iterrows():
                values = []
                for value in row:
                    if value is None:
                        values.append("NULL")
                    elif isinstance(value, bool):
                        values.append("TRUE" if value else "FALSE")
                    elif isinstance(value, (int, float)):
                        values.append(str(value))
                    else:
                        escaped = str(value).replace("'", "''")
                        values.append(f"'{escaped}'")
                literal = f"({', '.join(values)})"
                size += len(literal.encode("utf-8")) + (2 if rows else 0)
                if size > self._TRANSFER_MAX_SQL_BYTES:
                    raise ValueError(
                        f"Transfer INSERT exceeds the {self._TRANSFER_MAX_SQL_BYTES:,}-byte SQL limit. "
                        "Reduce batch_size or transfer smaller values."
                    )
                rows.append(literal)
            yield prefix + ", ".join(rows), len(rows)

    @staticmethod
    def _identifier_quote_char(dialect: str) -> str:
        backtick_dialects = ("mysql", "tidb", "starrocks", "doris", "hive", "spark", "bigquery", "clickhouse")
        return "`" if dialect in backtick_dialects else '"'

    @classmethod
    def _quote_column_identifier(cls, name: Any, dialect: str) -> str:
        text = str(name)
        if not text or "\x00" in text:
            raise ValueError(f"Invalid column name: {text!r}")
        quote_char = cls._identifier_quote_char(dialect)
        escaped = text.replace(quote_char, quote_char * 2)
        return f"{quote_char}{escaped}{quote_char}"

    @staticmethod
    def _is_missing_target_table_error(error: Any) -> bool:
        text = str(error or "").lower()
        missing_markers = (
            "does not exist",
            "doesn't exist",
            "no such table",
            "not found",
            "undefinedtable",
            "unknown table",
            "table_not_exists",
        )
        object_markers = ("table", "relation", "object", "catalog", "schema")
        return any(marker in text for marker in missing_markers) and any(marker in text for marker in object_markers)

    @classmethod
    def _infer_transfer_column_type(cls, series: Any, dialect: str) -> str:
        from datetime import date, datetime, time
        from decimal import Decimal

        from pandas.api import types as pd_types

        dialect = parse_dialect(str(dialect or "")).lower()

        def choose(default: str, *, sqlite: str = "", postgres: str = "", duckdb: str = "") -> str:
            if dialect == DBType.SQLITE:
                return sqlite or default
            if dialect in ("postgresql", "postgres"):
                return postgres or default
            if dialect == DBType.DUCKDB:
                return duckdb or default
            return default

        if pd_types.is_bool_dtype(series):
            return choose("BOOLEAN", sqlite="INTEGER")
        if pd_types.is_integer_dtype(series):
            return choose("BIGINT", sqlite="INTEGER")
        if pd_types.is_float_dtype(series):
            return choose("DOUBLE", sqlite="REAL", postgres="DOUBLE PRECISION")
        if pd_types.is_datetime64_any_dtype(series):
            return choose("TIMESTAMP", sqlite="TEXT")
        if pd_types.is_timedelta64_dtype(series):
            return choose("TEXT", duckdb="INTERVAL")

        non_null = series.dropna()
        if not non_null.empty:
            value = non_null.iloc[0]
            if isinstance(value, bool):
                return choose("BOOLEAN", sqlite="INTEGER")
            if isinstance(value, int):
                return choose("BIGINT", sqlite="INTEGER")
            if isinstance(value, float):
                return choose("DOUBLE", sqlite="REAL", postgres="DOUBLE PRECISION")
            if isinstance(value, Decimal):
                return "NUMERIC"
            if isinstance(value, datetime):
                return choose("TIMESTAMP", sqlite="TEXT")
            if isinstance(value, date):
                return choose("DATE", sqlite="TEXT")
            if isinstance(value, time):
                return choose("TIME", sqlite="TEXT")
            if isinstance(value, (bytes, bytearray, memoryview)):
                return choose("TEXT", duckdb="VARCHAR")
            if isinstance(value, (dict, list, tuple)):
                return choose("TEXT", duckdb="VARCHAR")

        return choose("TEXT", duckdb="VARCHAR")

    def _transfer_target_create_sql(self, target_conn: Any, target_table: str, df: Any) -> str:
        columns = list(df.columns)
        if not columns:
            raise ValueError("Cannot create target table because the source query returned no columns")

        dialect = str(getattr(target_conn, "dialect", "") or "").lower()
        operations = get_dialect_operations(connector=target_conn)
        seen_columns = set()
        column_defs = []
        for column in columns:
            column_key = str(column).casefold()
            if column_key in seen_columns:
                raise ValueError(
                    f"Cannot create target table because source query returned duplicate column '{column}'"
                )
            seen_columns.add(column_key)
            quoted_column = (
                operations.quote_identifier(column)
                if operations is not None
                else self._quote_column_identifier(column, dialect)
            )
            column_type = (
                operations.infer_transfer_type(df[column])
                if operations is not None
                else self._infer_transfer_column_type(df[column], dialect)
            )
            column_defs.append(f"  {quoted_column} {column_type}")

        return f"CREATE TABLE {target_table} (\n" + ",\n".join(column_defs) + "\n)"

    def _create_transfer_target_table(self, target_conn: Any, target_table: str, df: Any) -> FuncToolResult:
        if not hasattr(target_conn, "execute_ddl"):
            raise TypeError("Target datasource connector does not support DDL operations")

        create_sql = self._transfer_target_create_sql(target_conn, target_table, df)
        create_result = target_conn.execute_ddl(create_sql)
        if not create_result.success:
            return self._bulk_failure(
                create_result.error,
                error_code=getattr(create_result, "error_code", None),
                stage="target_prepare",
                prefix="Failed to create target table: ",
            )

        return FuncToolResult()

    @tool_contract(access="write", direct_call=False)
    @connection_scope
    def transfer_query_result(
        self,
        source_sql: str,
        source_datasource: Optional[str] = "",
        target_table: str = "",
        target_datasource: Optional[str] = "",
        mode: str = "replace",
        batch_size: int = 5000,
        timeout: Optional[int] = None,
    ) -> FuncToolResult:
        """Transfer query results into a target table.

        Keeps replace/append behavior and the existing one-million-row limit.
        batch_size must be 1..10000. The 1 MiB INSERT limit applies to SQL-literal batches, which native DuckDB bypasses.
        Native DuckDB transfers use a single transaction and register the input as a relation.
        Returns bounded metadata and short error summaries without echoing
        full SQL or query result sets.
        For a file deliverable, use export_query instead.

        Args:
            timeout: Optional source SELECT execution timeout in seconds. Requires
                adapter support. Driver and network read timeouts apply independently.
        """
        from datus.utils.bounded_tool_output import bound_data_tool_result

        try:
            result = self._transfer_query_result(
                source_sql, source_datasource, target_table, target_datasource, mode, batch_size, timeout
            )
        except Exception as exc:
            result = self._bulk_failure(exc, stage="validation")
        if result.success and isinstance(result.result, dict):
            result.result["source_sql_sha256"] = hashlib.sha256(source_sql.encode("utf-8")).hexdigest()
        return FuncToolResult.model_validate(bound_data_tool_result(result.model_dump(mode="json")))

    def _transfer_query_result(
        self,
        source_sql: str,
        source_datasource: Optional[str] = "",
        target_table: str = "",
        target_datasource: Optional[str] = "",
        mode: str = "replace",
        batch_size: int = 5000,
        timeout: Optional[int] = None,
    ) -> FuncToolResult:
        """
        Transfer query results from a source datasource to a target table in another datasource.

        Executes source_sql on source_datasource and writes the authorized results
        into target_table on target_datasource.

        Args:
            source_sql: SQL query to execute on the source datasource.
            source_datasource: Source datasource name. Uses default datasource if empty.
            target_table: Fully qualified target table name.
            target_datasource: Target datasource name. Uses default datasource if empty.
            mode: Transfer mode - 'replace' (TRUNCATE + INSERT, creating the target table if missing)
                  or 'append' (INSERT only).
            batch_size: Number of rows per batch for the batched SQL writer.
            timeout: Optional source SELECT execution timeout in seconds on supporting
                     adapters. Driver and network read timeouts apply independently.

        Returns:
            FuncToolResult with transfer metadata on success.
        """
        import pyarrow as pa

        from datus.tools.db_tools.duckdb_connector import DuckdbConnector, DuckDBTransferError
        from datus.utils.sql_utils import is_single_select_statement

        if timeout is not None:
            maximum = _sql_tool_max_timeout()
            if type(timeout) is not int or not 1 <= timeout <= maximum:
                return self._bulk_failure(
                    f"timeout must be an integer from 1 to {maximum} seconds.", stage="validation"
                )

        if self._uses_impersonation(source_datasource) or self._uses_impersonation(target_datasource):
            return self._bulk_failure(
                str(impersonation_refusal("cross-datasource transfer is unavailable")), stage="validation"
            )

        refusal = self._refuse_write_if_read_only("transfer_query_result", datasource=target_datasource)
        if refusal:
            return self._bulk_failure(refusal.error, stage="validation")

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or not 1 <= batch_size <= self._TRANSFER_MAX_BATCH_ROWS
        ):
            return self._bulk_failure(
                f"batch_size must be a positive integer between 1 and {self._TRANSFER_MAX_BATCH_ROWS}.",
                stage="validation",
            )
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*(\.[a-zA-Z_][a-zA-Z0-9_]*)*", target_table):
            return self._bulk_failure(
                f"Invalid target_table identifier: '{target_table}'. "
                "Only alphanumeric characters, underscores, and dots are allowed.",
                stage="validation",
            )
        if mode not in ("replace", "append"):
            return self._bulk_failure(
                f"Invalid mode '{mode}'. Supported modes: 'replace', 'append'.", stage="validation"
            )

        try:
            source_conn = self._get_connector(source_datasource)
        except Exception as exc:
            return self._bulk_failure(
                exc, stage="validation", prefix=f"Source datasource '{source_datasource}' is not available: "
            )
        effective_source = self._resolve_policy_datasource(source_datasource, connector=source_conn)
        if self._db_manager is None and source_datasource and source_datasource != effective_source:
            raise ValueError("Cannot select another source datasource from a fixed connector")

        sql, sql_type, runtime, decision, observation = self._prepare_bulk_read(
            source_sql, source_conn, effective_source
        )
        if sql_type not in (SQLType.SELECT, SQLType.METADATA_SHOW):
            raise ValueError("source_sql must be a SELECT or read-only metadata query.")
        if timeout is not None:
            if getattr(source_conn, "supports_query_timeout_override", False) is not True or not callable(
                getattr(source_conn, "execute_query", None)
            ):
                raise ValueError("Source datasource does not support a per-query timeout.")
            if not is_single_select_statement(sql, source_conn.dialect):
                raise ValueError("timeout requires a single source SELECT statement.")

        try:
            target_conn = self._get_connector(target_datasource)
        except Exception as exc:
            return self._bulk_failure(
                exc, stage="target_prepare", prefix=f"Target datasource '{target_datasource}' is not available: "
            )
        effective_target = self._resolve_policy_datasource(target_datasource, connector=target_conn)
        if self._db_manager is None and target_datasource and target_datasource != effective_target:
            raise ValueError("Cannot select another target datasource from a fixed connector")
        if self._check_sql_table_scope(f"INSERT INTO {target_table} VALUES (NULL)", target_conn):
            raise ValueError(f"Target table is outside scoped context: {target_table}")

        builtin_duckdb = isinstance(target_conn, DuckdbConnector)
        verify_context = decision.verify_context
        try:
            if verify_context is not None:
                verify_context()
            use_arrow = runtime.has_result_hooks
            execute_query = getattr(source_conn, "execute_query", None)
            fetched_arrow = use_arrow and callable(execute_query)
            if timeout is not None or fetched_arrow:
                options = {} if timeout is None else {"query_timeout_seconds": timeout}
                source_result = execute_query(sql, result_format="arrow" if use_arrow else "pandas", **options)
            else:
                execute_pandas = getattr(source_conn, "execute_pandas", None)
                if not callable(execute_pandas):
                    raise TypeError("Source datasource connector does not support pandas execution.")
                source_result = execute_pandas(sql)
            if not source_result.success:
                return self._bulk_failure(
                    source_result.error,
                    error_code=getattr(source_result, "error_code", None),
                    stage="source_read",
                    prefix="Source query failed: ",
                )

            data = source_result.sql_return
            self._check_transfer_row_limit(len(data))
            if verify_context is not None:
                verify_context()
            applied = set(decision.applied_policies)
            if use_arrow:
                table = data if fetched_arrow else pa.Table.from_pandas(data, preserve_index=False)
                if not isinstance(table, pa.Table):
                    raise TypeError("Source query must return an Arrow table")
                authorized = runtime.after_read_result(
                    table,
                    sql=sql,
                    datasource=effective_source,
                    dialect=source_conn.dialect,
                    policy_context=self.policy_context,
                )
                if not authorized.allowed:
                    raise PermissionError(authorized.reason or "Policy denied the query result")
                table = authorized.result
                if not isinstance(table, pa.Table):
                    raise TypeError("Result policies must return an Arrow table")
                self._check_transfer_row_limit(table.num_rows)
                data = table if builtin_duckdb else table.to_pandas(integer_object_nulls=True)
                applied.update(authorized.applied_policies)
            source_row_count = len(data)
            notify_read(
                ReadObservation(
                    phase="after_sql",
                    sql=sql,
                    applied_policy_ids=tuple(sorted(applied)),
                    **observation,
                )
            )
        except Exception as exc:
            return self._bulk_failure(exc, stage="source_read")

        if builtin_duckdb:
            if verify_context is not None:
                try:
                    verify_context()
                except Exception as exc:
                    return self._bulk_failure(exc, stage="source_read")

            def before_native_write(quoted_target: str) -> None:
                if self._check_sql_table_scope(f"INSERT INTO {quoted_target} VALUES (NULL)", target_conn):
                    raise ValueError(f"Target table is outside scoped context: {target_table}")

            try:
                native_result = target_conn.write_transfer_table(
                    target_table,
                    data,
                    mode,
                    lambda name, frame: self._transfer_target_create_sql(target_conn, name, frame),
                    before_native_write,
                )
            except DuckDBTransferError as exc:
                return self._bulk_failure(exc.error, stage=exc.stage)
            if native_result is not None:
                return self._transfer_success(
                    target_conn,
                    target_table,
                    mode,
                    batch_size,
                    effective_source,
                    effective_target,
                    source_row_count,
                    native_result.rows_written,
                    native_result.create_sql is not None,
                    native_result.create_sql,
                    resolved_target=native_result.resolved_target,
                )
            if use_arrow:
                try:
                    data = data.to_pandas(integer_object_nulls=True)
                except Exception as exc:
                    return self._bulk_failure(exc, stage="source_read")

        df = data
        # Keep the existing conversion and writer selection. Validate generated
        # INSERT sizes before replace can clear any existing target rows.
        try:
            target_operations = get_dialect_operations(connector=target_conn)
            normalized_df = df.where(df.notna(), other=None)
            normalized_df = normalized_df.astype(object).where(normalized_df.notna(), other=None)
            dialect = str(getattr(target_conn, "dialect", "") or "").lower()
            if target_operations is None:
                for _ in self._transfer_insert_batches(normalized_df, target_table, dialect, batch_size):
                    pass
            elif source_row_count:
                # The registered bound writer uses this quoted-column/named-bind
                # template. Row values are parameters, not part of the SQL text.
                columns = ", ".join(target_operations.quote_identifier(column) for column in normalized_df.columns)
                binds = ", ".join(f":p{index}" for index in range(len(normalized_df.columns)))
                insert_sql = f"INSERT INTO {target_table} ({columns}) VALUES ({binds})"
                if len(insert_sql.encode("utf-8")) > self._TRANSFER_MAX_SQL_BYTES:
                    raise ValueError(
                        f"Transfer INSERT exceeds the {self._TRANSFER_MAX_SQL_BYTES:,}-byte SQL limit. "
                        "Use fewer or shorter source column aliases."
                    )
        except Exception as exc:
            return self._bulk_failure(exc, stage="target_prepare")

        if verify_context is not None:
            try:
                verify_context()
            except Exception as exc:
                return self._bulk_failure(exc, stage="source_read")

        # Replace clears the target even when the authorized result is empty.
        target_table_created = False
        if mode == "replace":
            target_missing = False
            try:
                truncate_result = target_conn.execute_ddl(f"TRUNCATE TABLE {target_table}")
            except Exception as exc:
                if not self._is_missing_target_table_error(exc):
                    return self._bulk_failure(exc, stage="target_prepare", prefix="Failed to truncate target table: ")
                target_missing = True
            else:
                if not truncate_result.success:
                    target_missing = self._is_missing_target_table_error(truncate_result.error)
                if not truncate_result.success and not target_missing:
                    return self._bulk_failure(
                        truncate_result.error,
                        error_code=getattr(truncate_result, "error_code", None),
                        stage="target_prepare",
                        prefix="Failed to truncate target table: ",
                    )
            if target_missing:
                try:
                    create_result = self._create_transfer_target_table(target_conn, target_table, df)
                    if not create_result.success:
                        return create_result
                    target_table_created = True
                except Exception as exc:
                    return self._bulk_failure(exc, stage="target_prepare", prefix="Failed to create target table: ")
                try:
                    if hasattr(target_conn, "connection") and hasattr(target_conn.connection, "commit"):
                        target_conn.connection.commit()
                except Exception as exc:
                    return self._bulk_failure(exc, stage="commit", prefix="Failed to commit target table creation: ")

        rows_written = 0
        stage = "target_write"
        if source_row_count:
            try:
                if target_operations is not None:
                    rows_written = int(
                        target_operations.write_dataframe(target_conn, target_table, normalized_df, batch_size)
                    )
                else:
                    for insert_sql, batch_rows in self._transfer_insert_batches(
                        normalized_df, target_table, dialect, batch_size
                    ):
                        result = target_conn.execute_insert(insert_sql)
                        if not result.success:
                            return self._bulk_failure(
                                result.error,
                                error_code=getattr(result, "error_code", None),
                                stage=stage,
                                prefix=f"Transfer failed after writing {rows_written} rows: ",
                            )
                        rows_written += batch_rows

                    stage = "commit"
                    if hasattr(target_conn, "connection") and hasattr(target_conn.connection, "commit"):
                        target_conn.connection.commit()
            except Exception as exc:
                return self._bulk_failure(
                    exc, stage=stage, prefix=f"Transfer failed after writing {rows_written} rows: "
                )

        return self._transfer_success(
            target_conn,
            target_table,
            mode,
            batch_size,
            effective_source,
            effective_target,
            source_row_count,
            rows_written,
            target_table_created,
        )

    def _transfer_success(
        self,
        target_conn: BaseSqlConnector,
        target_table: str,
        mode: str,
        batch_size: int,
        effective_source: str | None,
        effective_target: str | None,
        source_row_count: int,
        rows_written: int,
        target_table_created: bool,
        target_table_create_sql: str | None = None,
        resolved_target: tuple[str, str, str] | None = None,
    ) -> FuncToolResult:
        message = "Transfer completed successfully"
        if not source_row_count:
            if target_table_created:
                message = "Transfer completed (empty result set - target table created)"
            elif mode == "replace":
                message = "Transfer completed (empty result set - target table truncated)"
            else:
                message = "Transfer completed (empty result set)"
        source_name = effective_source or ""
        target_name = effective_target or self._default_datasource
        return FuncToolResult(
            result={
                "message": message,
                "source_datasource": source_name,
                "target_table": target_table,
                "target_datasource": target_name,
                "mode": mode,
                "rows_transferred": rows_written,
                "target_table_created": target_table_created,
                **({"target_table_create_sql": target_table_create_sql} if target_table_create_sql is not None else {}),
                "source_row_count": source_row_count,
                "source_row_count_verified": True,
                "transferred_row_count": rows_written,
                "batch_size": batch_size,
                "deliverable_target": self._build_transfer_target(
                    source_datasource=source_name,
                    target_datasource=target_name,
                    target_table=target_table,
                    source_row_count=source_row_count,
                    transferred_row_count=rows_written,
                    target_active_database=self._active_database_of(target_conn) if resolved_target is None else "",
                    resolved_target=resolved_target,
                ),
            }
        )

    def _check_transfer_row_limit(self, row_count: int) -> None:
        if row_count > self._TRANSFER_MAX_ROWS:
            raise ValueError(
                f"Result set has {row_count:,} rows, exceeding the {self._TRANSFER_MAX_ROWS:,} row limit. "
                "Please add WHERE conditions to transfer in smaller batches."
            )

    @staticmethod
    def _build_transfer_target(
        source_datasource: str,
        target_datasource: str,
        target_table: str,
        source_row_count: int,
        transferred_row_count: int,
        target_active_database: str = "",
        resolved_target: tuple[str, str, str] | None = None,
    ) -> Dict[str, Any]:
        """Construct the ``deliverable_target`` payload for a transfer call.

        ``TableTarget.database`` gets the *physical* database the transfer
        wrote into — taken from the bound target when available, from the parsed
        ``target_table`` identifier when
        it carries a ``db.schema.table`` qualifier, otherwise from the
        target connector's active namespace (``target_active_database``).
        It is left empty when neither is available: the datasource key is a
        connection profile, not a database, and must not stand in for one
        (connector routing already uses ``target_datasource``).
        """
        from datus.utils.sql_utils import parse_table_name_parts
        from datus.validation.report import DBRef, TableTarget, TransferTarget

        if resolved_target is not None:
            effective_database, schema, table = resolved_target
        else:
            parts = parse_table_name_parts(target_table)
            effective_database = parts.get("database_name") or parts.get("catalog_name") or target_active_database or ""
            schema = parts.get("schema_name") or None
            table = parts.get("table_name") or target_table

        tgt = TransferTarget(
            source=DBRef(name=source_datasource),
            target=TableTarget(
                datasource=target_datasource,
                database=effective_database,
                db_schema=schema,
                table=table,
            ),
            source_row_count=source_row_count,
            transferred_row_count=transferred_row_count,
        )
        return tgt.model_dump(by_alias=True, exclude_none=True)

    # ==================== Migration Target Wrappers ====================
    #
    # Thin wrappers over ``MigrationTargetMixin`` methods on the underlying
    # connector. Uses duck typing so any datus-db-core >= the version that
    # introduced the Mixin is supported. When the connector does not expose
    # these methods, we return safe fallback values so the migration agent
    # can continue in pure-LLM mode.

    @connection_scope
    @mcp_tool()
    @tool_contract(access="read", direct_call=True)
    def get_migration_capabilities(self, datasource: Optional[str] = "") -> FuncToolResult:
        """
        Get migration target hints (dialect_family, requires, forbids, type_hints,
        example_ddl) for the specified target datasource.

        Args:
            datasource: Target datasource name. Uses the default datasource if empty.

        Returns:
            When the adapter implements ``MigrationTargetMixin``:
              success=1, result = the capability dict.
            Otherwise:
              success=1, result = {"supported": False, "warning": "..."}.
        """
        try:
            connector = self._get_connector(datasource)
        except DatusException as e:
            return FuncToolResult(success=0, error=str(e))

        if not hasattr(connector, "describe_migration_capabilities"):
            return FuncToolResult(
                result={
                    "supported": False,
                    "dialect_family": getattr(connector, "dialect", "unknown"),
                    "warning": (
                        "Adapter does not expose migration hints (MigrationTargetMixin not implemented); "
                        "falling back to pure LLM mode. DDL generation will rely on the LLM's own "
                        "knowledge of this dialect."
                    ),
                }
            )

        try:
            capabilities = connector.describe_migration_capabilities()
        except Exception as e:
            logger.warning(f"describe_migration_capabilities failed on {datasource}: {e}")
            return FuncToolResult(
                result={
                    "supported": False,
                    "warning": f"Adapter raised while describing capabilities: {e}",
                }
            )
        return FuncToolResult(result=capabilities)

    @connection_scope
    @mcp_tool()
    @tool_contract(access="read", direct_call=True)
    def suggest_table_layout(self, datasource: Optional[str] = "", columns_json: str = "[]") -> FuncToolResult:
        """
        Suggest dialect-specific table layout (distribution/partition/order) for
        the target datasource, given the source columns.

        Args:
            datasource: Target datasource name. Uses the default datasource if empty.
            columns_json: JSON array of source column defs. Each element must
                be an object with keys ``name`` (str), ``type`` (str), and
                ``nullable`` (bool). Example::

                    [{"name": "id", "type": "BIGINT", "nullable": false}]

        Returns:
            When the adapter implements the Mixin: result = suggestion dict
            (possibly empty for OLTP). Otherwise: result = {}.
        """
        try:
            columns = json.loads(columns_json) if columns_json else []
        except json.JSONDecodeError as e:
            return FuncToolResult(success=0, error=f"Invalid columns_json: {e}")
        if not isinstance(columns, list):
            return FuncToolResult(success=0, error="columns_json must be a JSON array")

        try:
            connector = self._get_connector(datasource)
        except DatusException as e:
            return FuncToolResult(success=0, error=str(e))

        if not hasattr(connector, "suggest_table_layout"):
            return FuncToolResult(result={})

        try:
            suggestion = connector.suggest_table_layout(columns)
        except Exception as e:
            logger.warning(f"suggest_table_layout failed on {datasource}: {e}")
            return FuncToolResult(result={})
        return FuncToolResult(result=suggestion)

    @connection_scope
    @mcp_tool()
    @tool_contract(access="write", direct_call=True)
    def validate_ddl(
        self,
        datasource: Optional[str] = "",
        database: Optional[str] = "",
        ddl: str = "",
        target_table: Optional[str] = None,
    ) -> FuncToolResult:
        """
        Statically validate a CREATE TABLE DDL against the target dialect's rules.
        Optionally runs ``dry_run_ddl`` (actual CREATE + DROP to a temp table)
        when ``target_table`` is provided and the adapter supports it.

        Args:
            datasource: Target datasource name. Uses the default datasource if empty.
            ddl: The CREATE TABLE DDL to validate.
            target_table: If provided, attempt dry-run using this table name.

        Returns:
            result = {"errors": [...], "validated": true|false}. Empty errors
            with validated=True means static checks passed.
            When the adapter has no Mixin, returns validated=False with no errors
            (the LLM is solely responsible for correctness).
        """
        if not ddl or not ddl.strip():
            return FuncToolResult(success=0, error="Empty DDL statement")

        try:
            connector = self._get_connector(datasource, database)
        except DatusException as e:
            return FuncToolResult(success=0, error=str(e))

        if not hasattr(connector, "validate_ddl"):
            return FuncToolResult(result={"errors": [], "validated": False})

        errors: List[str] = []
        try:
            static_errors = connector.validate_ddl(ddl)
            if static_errors:
                errors.extend(static_errors)
        except Exception as e:
            logger.warning(f"validate_ddl static check failed on {datasource}: {e}")
            errors.append(f"Static check raised unexpectedly: {e}")

        # If static errors were found, skip dry_run — DDL is already invalid.
        if target_table and not errors and hasattr(connector, "dry_run_ddl"):
            # The dry-run is a real CREATE + DROP, so it is gated like every
            # other write path. MCP calls reach this with no PermissionHooks.
            refusal = self._refuse_write_if_read_only("validate_ddl", datasource=datasource)
            if refusal:
                return refusal
            try:
                dry_errors = connector.dry_run_ddl(ddl, target_table)
                if dry_errors:
                    errors.extend(dry_errors)
            except NotImplementedError:
                # Adapter chose not to implement dry-run — static check is the ceiling.
                pass
            except Exception as e:
                logger.warning(f"dry_run_ddl failed on {datasource}: {e}")
                errors.append(f"Dry-run raised unexpectedly: {e}")

        return FuncToolResult(result={"errors": errors, "validated": True})


def db_function_tool_instance(
    agent_config: AgentConfig,
    database_name: str = "",
    sub_agent_name: Optional[str] = None,
    *,
    datasource: str = "",
) -> DBFuncTool:
    """Create a DBFuncTool instance. Auto-creates DBManager from agent_config.

    ``datasource`` is the datasource key (routing); ``database_name`` is the physical database (metadata).
    """
    return DBFuncTool(
        agent_config=agent_config,
        default_datasource=datasource or None,
        default_database=database_name or None,
        sub_agent_name=sub_agent_name,
    )


def db_function_tool_instance_multi(
    agent_config: AgentConfig,
    sub_agent_name: Optional[str] = None,
    connector_cache_size: int = DBFuncTool.DEFAULT_CONNECTOR_CACHE_SIZE,
) -> DBFuncTool:
    """Create a DBFuncTool instance (kept for backward compatibility)."""
    return DBFuncTool(
        agent_config=agent_config,
        sub_agent_name=sub_agent_name,
        connector_cache_size=connector_cache_size,
    )


def db_function_tools(
    agent_config: AgentConfig,
    database_name: str = "",
    sub_agent_name: Optional[str] = None,
    *,
    datasource: str = "",
) -> List[Tool]:
    return db_function_tool_instance(
        agent_config, database_name, sub_agent_name, datasource=datasource
    ).available_tools()
