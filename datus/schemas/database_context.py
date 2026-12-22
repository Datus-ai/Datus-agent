# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Non-secret, immutable database coordinates resolved once for an execution."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional

EXECUTION_CONTEXT_META_KEY = "execution_context"


@dataclass(frozen=True)
class DatabaseExecutionContext:
    datasource: str = ""
    catalog: str = ""
    database: str = ""
    schema: str = ""

    @classmethod
    def from_mapping(cls, values: Optional[Mapping[str, Any]] = None) -> DatabaseExecutionContext:
        values = values or {}

        def value(*keys: str) -> str:
            for key in keys:
                item = values.get(key)
                if item is not None and str(item).strip():
                    return str(item).strip()
            return ""

        return cls(
            datasource=value("datasource"),
            catalog=value("catalog", "catalog_name"),
            database=value("database", "database_name"),
            schema=value("schema", "db_schema", "schema_name"),
        )

    def to_dict(self, *, aliases: bool = False, include_empty: bool = False) -> dict[str, str]:
        result = {key: value for key, value in asdict(self).items() if value or include_empty}
        if aliases:
            for key, names in {
                "catalog": ("catalog_name",),
                "database": ("database_name",),
                "schema": ("db_schema", "schema_name"),
            }.items():
                if key in result:
                    result.update({name: result[key] for name in names})
        return result

    @property
    def identity(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


def execution_context_for_node(agent_config: Any, user_input: Any = None) -> DatabaseExecutionContext:
    """Return the effective coordinates used for session identity and routing."""
    context, _ = resolve_execution_context(agent_config, user_input)
    return context


def resolve_execution_context(
    agent_config: Any, user_input: Any = None, *, requested_datasource: str | None = None, active_database: str = ""
) -> tuple[DatabaseExecutionContext, bool]:
    """Resolve a turn without tools. A pinned snapshot also owns explicitly empty fields."""
    getter = getattr(agent_config, "runtime_db_context", None)
    try:
        runtime = getter() if callable(getter) else {}
    except Exception as exc:
        from datus.utils.loggings import get_logger

        get_logger(__name__).debug("Unable to read runtime database context: %s", exc)
        runtime = {}
    runtime = runtime if isinstance(runtime, dict) else {}
    selected = DatabaseExecutionContext.from_mapping(runtime)
    if selected.datasource:
        return selected, True

    current = getattr(agent_config, "current_datasource", "") or ""
    datasource = (requested_datasource or "").strip() or current
    if datasource != current:
        # A partial runtime belongs to the configured source. In particular,
        # current_db_config(unknown) would silently return that source's config.
        selected = DatabaseExecutionContext()
        active_database = ""
        services = getattr(agent_config, "services", None)
        if datasource not in (getattr(services, "datasources", None) or {}):
            return DatabaseExecutionContext(datasource=datasource), False
    try:
        config = agent_config.current_db_config(datasource) if datasource else None
    except Exception:
        config = None
    database = (
        getattr(user_input, "database", None)
        or selected.database
        or active_database
        or getattr(config, "database", None)
    )
    # Only a workflow choosing a secondary needs its file-derived default.
    # Existing session identities omit databases inferred from a URI.
    if datasource != current and not database and config and not getattr(config, "path_pattern", None):
        default_name = getattr(agent_config, "default_database_name", None)
        if callable(default_name):
            database = default_name(datasource)
    context = DatabaseExecutionContext.from_mapping(
        {
            "datasource": datasource,
            "catalog": getattr(user_input, "catalog", None) or selected.catalog or getattr(config, "catalog", None),
            "database": database,
            "schema": getattr(user_input, "db_schema", None) or selected.schema or getattr(config, "schema", None),
        }
    )
    return context, False
