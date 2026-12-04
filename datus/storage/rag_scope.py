# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Build sub-agent scope filters for RAG classes.

RAG classes call ``_build_sub_agent_filter`` to restrict data access
based on a sub-agent's scoped context (table filter or subject filter).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

from datus_storage_base.conditions import Node

from datus.schemas.agent_models import SubAgentConfig
from datus.storage.scoped_filter import ScopedFilterBuilder
from datus.utils.loggings import get_logger

if TYPE_CHECKING:
    from datus.configuration.agent_config import AgentConfig
    from datus.storage.base import BaseEmbeddingStore

logger = get_logger(__name__)


def _build_sub_agent_filter(
    agent_config: "AgentConfig",
    sub_agent_name: Optional[str],
    storage: "BaseEmbeddingStore",
    check_scope_attr: str,
    table_column: str = "table_name",
    fail_closed: bool = False,
    resolve_exact_sql: Optional[Callable[[Node, str], Node]] = None,
) -> Optional[Node]:
    """Build scope filter from sub-agent's scoped context.

    ``table_column`` names the column holding the physical table name in the
    target store, and only applies to the ``tables`` scope.
    ``fail_closed`` rejects a declared subject scope that resolves to no nodes.
    """
    if not sub_agent_name:
        return None

    raw_config = agent_config.sub_agent_config(sub_agent_name)
    if not raw_config:
        return None

    sub_agent_config = SubAgentConfig.model_validate(raw_config)
    if not sub_agent_config.has_scoped_context_by(check_scope_attr):
        return None

    scope_value = getattr(sub_agent_config.scoped_context, check_scope_attr, None)
    grouped_tables = check_scope_attr == "tables" and sub_agent_config.scoped_context.tables_by_datasource is not None
    if grouped_tables:
        source = agent_config.current_datasource
        scopes = sub_agent_config.scoped_context.tables_by_datasource
        if source not in scopes:
            from datus.utils.exceptions import DatusException, ErrorCode

            raise DatusException(
                code=ErrorCode.COMMON_VALIDATION_FAILED,
                message=f"Datasource '{source}' is outside the scoped context.",
            )
        scope_value = scopes[source]
    if not scope_value and not grouped_tables:
        return None

    if check_scope_attr == "tables":
        dialect = getattr(agent_config, "db_type", "")
        table_filter = ScopedFilterBuilder.build_table_filter(scope_value, dialect, table_column)
        if grouped_tables and table_filter is None:
            from datus.utils.exceptions import DatusException, ErrorCode

            raise DatusException(
                code=ErrorCode.COMMON_VALIDATION_FAILED,
                message=f"Datasource '{source}' has no valid table scope; use '*' to explicitly allow all tables.",
            )
        return table_filter
    elif check_scope_attr in ("metrics", "sqls"):
        subject_tree = getattr(storage, "subject_tree", None)
        if subject_tree is None:
            from datus.utils.exceptions import DatusException, ErrorCode

            raise DatusException(
                code=ErrorCode.COMMON_VALIDATION_FAILED,
                message=(
                    f"Cannot build scope filter for sub-agent '{sub_agent_name}' "
                    f"(scope attr='{check_scope_attr}'): storage has no subject_tree. "
                    "Refusing to return unscoped storage."
                ),
            )
        condition = ScopedFilterBuilder.build_subject_filter(
            scope_value,
            subject_tree,
            field=check_scope_attr,
            resolve_exact_sql=resolve_exact_sql,
        )
        if fail_closed and condition is None:
            raise ValueError(f"Configured {check_scope_attr} scope does not resolve to an existing subject.")
        return condition

    return None
