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

from datus_storage_base.conditions import Node, and_, eq, or_

from datus.schemas.agent_models import SubAgentConfig
from datus.storage.scoped_filter import ScopedFilterBuilder, build_selected_subject_filter
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import get_logger

if TYPE_CHECKING:
    from datus.configuration.agent_config import AgentConfig
    from datus.storage.base import BaseEmbeddingStore

logger = get_logger(__name__)


def can_read_project_subjects(sub_agent_name: Optional[str], config: Optional[SubAgentConfig]) -> bool:
    """Only plain Chat may use the project roster without explicit subject selections."""
    return sub_agent_name == "chat" and (
        config is None or (config.scoped_context is None and not config.scoped_kb_path)
    )


def subject_datasources(
    agent_config: "AgentConfig", sub_agent_name: Optional[str], current_datasource: str
) -> tuple[set[str], Optional[SubAgentConfig]]:
    """Resolve the effective subject selection against the project's live connections."""
    raw = agent_config.sub_agent_config(sub_agent_name) if sub_agent_name else None
    # Tool registration may apply its own defaults for unrelated node settings.
    config = raw or None
    if raw and not isinstance(raw, SubAgentConfig):
        config = SubAgentConfig(scoped_context=raw.get("scoped_context"), scoped_kb_path=raw.get("scoped_kb_path"))
    scope = config.scoped_context if config else None
    grouped = scope.subjects_by_datasource if scope else None
    if grouped is not None:
        return set(grouped).intersection(agent_config.services.datasources), config
    if can_read_project_subjects(sub_agent_name, config):
        return set(agent_config.services.datasources), config
    # Ungrouped direct callers can supply a turn-local runtime.
    return ({current_datasource} if current_datasource else set()), config


def validate_subject_datasource(
    agent_config: "AgentConfig",
    sub_agent_name: Optional[str],
    *,
    datasource: str,
    current_datasource: str,
) -> bool:
    """Validate an explicit source and decide whether to use source-specific readers."""
    sources, config = subject_datasources(agent_config, sub_agent_name, current_datasource)
    if datasource not in sources:
        raise DatusException(
            ErrorCode.COMMON_VALIDATION_FAILED, message=f"Datasource '{datasource}' is outside the subject scope."
        )
    scope = config.scoped_context if config else None
    return datasource != current_datasource or (scope is not None and scope.subjects_by_datasource is not None)


def _build_sub_agent_filter(
    agent_config: "AgentConfig",
    sub_agent_name: Optional[str],
    storage: "BaseEmbeddingStore",
    check_scope_attr: str,
    table_column: str = "table_name",
    fail_closed: bool = False,
    resolve_exact_sql: Optional[Callable[[Node, str], Node]] = None,
    datasource: Optional[str] = None,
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

    context = sub_agent_config.scoped_context
    grouped_subjects = context.subjects_by_datasource
    if check_scope_attr in ("metrics", "sqls") and grouped_subjects is not None:
        source = datasource or agent_config.current_datasource
        if source not in grouped_subjects:
            raise DatusException(
                ErrorCode.COMMON_VALIDATION_FAILED, message=f"Datasource '{source}' is outside the subject scope."
            )
        subject_tree = storage.subject_tree
        kind = "metric" if check_scope_attr == "metrics" else "reference_sql"
        selected = [item for item in grouped_subjects[source] if item.kind == kind]
        conditions = []
        if selected:
            condition = build_selected_subject_filter(selected, subject_tree, resolve_exact_sql)
            if condition is not None:
                conditions.append(condition)
        legacy = (context.legacy_subjects_by_datasource or {}).get(source)
        if legacy == "":
            return None  # Historical empty subject scopes used the entire datasource.
        if legacy:
            condition = ScopedFilterBuilder.build_subject_filter(
                legacy, subject_tree, field=check_scope_attr, resolve_exact_sql=resolve_exact_sql
            )
            if condition is not None:
                conditions.append(condition)
        return or_(*conditions) if conditions else and_(eq("subject_node_id", -1), eq("subject_node_id", -2))

    scope_value = getattr(context, check_scope_attr, None)
    grouped_tables = check_scope_attr == "tables" and sub_agent_config.scoped_context.tables_by_datasource is not None
    if grouped_tables:
        source = agent_config.current_datasource
        scopes = sub_agent_config.scoped_context.tables_by_datasource
        if source not in scopes:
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
        if grouped_tables and not scope_value and grouped_subjects is not None:
            return and_(eq(table_column, ""), eq(table_column, "*"))
        if grouped_tables and table_filter is None:
            raise DatusException(
                code=ErrorCode.COMMON_VALIDATION_FAILED,
                message=f"Datasource '{source}' has no valid table scope; use '*' to explicitly allow all tables.",
            )
        return table_filter
    elif check_scope_attr in ("metrics", "sqls"):
        subject_tree = getattr(storage, "subject_tree", None)
        if subject_tree is None:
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
            raise DatusException(
                ErrorCode.COMMON_VALIDATION_FAILED,
                message=f"Configured {check_scope_attr} scope does not resolve to an existing subject.",
            )
        return condition

    return None
