# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.
# -*- coding: utf-8 -*-
import json
from typing import Any, Callable, Dict, List, Literal, Optional

from agents import Tool

from datus.configuration.agent_config import AgentConfig
from datus.schemas.agent_models import SubAgentConfig
from datus.storage.metric.store import MetricRAG
from datus.storage.rag_scope import can_read_project_subjects, validate_subject_datasource
from datus.storage.reference_sql.store import ReferenceSqlRAG
from datus.storage.reference_template.store import ReferenceTemplateRAG
from datus.storage.semantic_dataset.store import MetricKindNotHere, SemanticDatasetRAG
from datus.tools.func_tool.base import FuncToolResult, normalize_null, trans_to_function_tool
from datus.tools.registry.contracts import tool_contract
from datus.tools.semantic_tools.osi_document import normalize_display_name
from datus.utils.loggings import get_logger
from datus.utils.mcp_decorators import mcp_tool, mcp_tool_class
from datus.utils.reference_paths import format_scope_reference

logger = get_logger(__name__)


_NAME = "context_search_tools"
_NAME_LIST_SUBJECT_TREE = "context_search_tools.list_subject_tree"
_NAME_METRICS = "context_search_tools.search_metrics"
_NAME_SQL = "context_search_tools.search_reference_sql"
_NAME_GET_SQL = "context_search_tools.get_reference_sql"
_NAME_SEMANTIC = "context_search_tools.search_semantic_objects"
_NAME_TEMPLATE = "reference_template_tools"
_NAME_TEMPLATE_SEARCH = "reference_template_tools.search_reference_template"
_NAME_TEMPLATE_GET = "reference_template_tools.get_reference_template"
_NAME_TEMPLATE_RENDER = "reference_template_tools.render_reference_template"


@mcp_tool_class(
    name="context_tool",
    availability_property="has_context_tools",
)
class ContextSearchTools:
    permission_category: str = "context_search_tools"

    @classmethod
    def create_dynamic(cls, agent_config: AgentConfig, sub_agent_name: Optional[str] = None) -> "ContextSearchTools":
        """
        Create ContextSearchTools instance for dynamic mode.

        Args:
            agent_config: Agent configuration
            sub_agent_name: Optional sub-agent name

        Returns:
            ContextSearchTools instance
        """
        return cls(agent_config, sub_agent_name=sub_agent_name)

    @classmethod
    def create_static(
        cls,
        agent_config: AgentConfig,
        sub_agent_name: Optional[str] = None,
        database_name: Optional[str] = None,
    ) -> "ContextSearchTools":
        """
        Create ContextSearchTools instance for static mode.

        Args:
            agent_config: Agent configuration
            sub_agent_name: Optional sub-agent name
            database_name: Optional database name (unused, for API compatibility)

        Returns:
            ContextSearchTools instance
        """
        return cls(agent_config, sub_agent_name=sub_agent_name)

    def __init__(self, agent_config: AgentConfig, sub_agent_name: Optional[str] = None):
        self.agent_config = agent_config
        self.sub_agent_name = sub_agent_name
        self.metric_rag = MetricRAG(agent_config, sub_agent_name)
        self.semantic_rag = SemanticDatasetRAG(agent_config, sub_agent_name)
        self.reference_sql_store = ReferenceSqlRAG(agent_config, sub_agent_name)
        self.reference_template_store = ReferenceTemplateRAG(agent_config, sub_agent_name)

        # Initialize SubjectTreeStore for domain hierarchy
        self.subject_tree = self.metric_rag.storage.subject_tree

        raw_sub_agent_config = self.agent_config.sub_agent_config(sub_agent_name) if sub_agent_name else None
        if raw_sub_agent_config:
            self.sub_agent_config = SubAgentConfig.model_validate(raw_sub_agent_config)
        else:
            self.sub_agent_config = None
        self.has_semantic_objects = self.semantic_rag.get_size() > 0
        self.has_reference_templates = self.reference_template_store.get_reference_template_size() > 0

    def _grouped_context(self):
        if not self.sub_agent_name:
            return None
        raw = self.agent_config.sub_agent_config(self.sub_agent_name)
        context = SubAgentConfig.model_validate(raw).scoped_context if raw else None
        return context if context and context.subjects_by_datasource is not None else None

    def _needs_subject_routing(self, datasource: Optional[str], store: MetricRAG | ReferenceSqlRAG) -> bool:
        """Validate grouped defaults while keeping their bound readers and reference templates."""
        if not datasource and self._grouped_context() is None:
            return False
        routed = validate_subject_datasource(
            self.agent_config,
            self.sub_agent_name,
            datasource=datasource or store.datasource_id,
            current_datasource=store.datasource_id,
        )
        return bool(datasource) and routed

    @property
    def has_metrics(self) -> bool:
        context = self._grouped_context()
        if context is not None:
            return any(
                item.kind == "metric" for entries in context.subjects_by_datasource.values() for item in entries
            ) or bool(context.legacy_subjects_by_datasource)
        try:
            return self.metric_rag.get_metrics_size() > 0
        except Exception as exc:
            logger.warning("Metric context is unavailable for the configured scope: %s", exc)
            return False

    @property
    def has_reference_sql(self) -> bool:
        context = self._grouped_context()
        if context is not None:
            return any(
                item.kind == "reference_sql" for entries in context.subjects_by_datasource.values() for item in entries
            ) or bool(context.legacy_subjects_by_datasource)
        try:
            return self.reference_sql_store.get_reference_sql_size() > 0
        except Exception as exc:
            logger.warning("SQL context is unavailable for the configured scope: %s", exc)
            return False

    def _has_tool_permission(self, tool_namespace: str, *tool_names: str) -> bool:
        if not self.sub_agent_config:
            return True

        tool_list = self.sub_agent_config.tool_list
        # An empty/undeclared tool_list means the sub-agent did not restrict its
        # toolset, so it inherits the node's defaults — allow (same semantics as
        # having no sub_agent_config above). Only a NON-empty list acts as an
        # explicit allowlist that restricts. Without this, a named node whose
        # ``agentic_nodes.<name>`` block omits ``tools:`` gets ``tool_list == []``
        # and every context-search tool is silently denied, even though the
        # node's DEFAULT_TOOLS enables ``context_search_tools.*``.
        if not tool_list:
            return True

        return (
            tool_namespace in tool_list
            or f"{tool_namespace}.*" in tool_list
            or any(tool_name in tool_list for tool_name in tool_names)
        )

    def _has_context_tool_permission(self, *tool_names: str) -> bool:
        return self._has_tool_permission(_NAME, *tool_names)

    def _can_search_other_sources(self) -> bool:
        # Do not hide discovery tools when only another project source has a KB.
        return can_read_project_subjects(self.sub_agent_name, self.sub_agent_config) and any(
            name != self.metric_rag.datasource_id for name in self.agent_config.services.datasources
        )

    def _show_metrics(self):
        return (self.has_metrics or self._can_search_other_sources()) and self._has_context_tool_permission(
            _NAME_METRICS
        )

    def _show_sql(self):
        return (self.has_reference_sql or self._can_search_other_sources()) and self._has_context_tool_permission(
            _NAME_SQL,
            _NAME_GET_SQL,
        )

    def _show_template(self):
        return self.has_reference_templates and (
            self._has_context_tool_permission(_NAME_LIST_SUBJECT_TREE)
            or self._has_tool_permission(
                _NAME_TEMPLATE,
                _NAME_TEMPLATE_SEARCH,
                _NAME_TEMPLATE_GET,
                _NAME_TEMPLATE_RENDER,
            )
        )

    def _show_semantic_objects(self):
        return self.has_semantic_objects and self._has_context_tool_permission(_NAME_SEMANTIC)

    def _show_subject_tree(self):
        has_subject_entries = self.has_metrics or self.has_reference_sql or self.has_reference_templates
        return (has_subject_entries or self._can_search_other_sources()) and self._has_context_tool_permission(
            _NAME_LIST_SUBJECT_TREE
        )

    @staticmethod
    def all_tools_name() -> List[str]:
        from datus.utils.class_utils import get_public_instance_methods

        result = []
        for name in get_public_instance_methods(ContextSearchTools).keys():
            if name == "available_tools":
                continue
            result.append(name)
        return result

    def available_tools(self, *, tool_factory: Callable = trans_to_function_tool) -> List[Tool]:
        tools = []
        has_subject_tree = False

        if self._show_subject_tree():
            tools.append(tool_factory(self.list_subject_tree))
            has_subject_tree = True

        if self._show_metrics():
            if not has_subject_tree:
                tools.append(tool_factory(self.list_subject_tree))
                has_subject_tree = True
            tools.append(tool_factory(self.search_metrics))

        if self._show_sql():
            if not has_subject_tree:
                tools.append(tool_factory(self.list_subject_tree))
                has_subject_tree = True
            tools.append(tool_factory(self.search_reference_sql))
            tools.append(tool_factory(self.get_reference_sql))

        if self._show_semantic_objects():
            tools.append(tool_factory(self.search_semantic_objects))

        if self._show_template():
            if not has_subject_tree:
                tools.append(tool_factory(self.list_subject_tree))
            # Note: reference_template tools are registered via ReferenceTemplateTools class,
            # but we ensure list_subject_tree is available for navigation

        return tools

    @mcp_tool()
    @tool_contract(access="read", direct_call=True)
    def list_subject_tree(self, datasource: Optional[str] = None) -> FuncToolResult:
        """
        Get the domain-layer taxonomy from subject_tree store.
        Use this when a knowledge lookup needs an unknown subject path.
        A known path, entry, physical table, or specified file does not require this lookup.

        The response has the structure:
        {
            "<domain>": {
                "<layer1>": {
                    "<layer2>": {
                        "metrics": <[name1, name2, ...], optional>,
                        "reference_sql": <[name1, name2, ...], optional>
                    },
                    ...
                },
                ...
            },
            ...
        }

        Note that the hierarchy of this subject_tree is indeterminate.
        Pass datasource to list subjects from another allowed data source.
        """
        return self._subject_tree(datasource, metrics_only=False)

    def _metric_subject_tree(self, datasource: Optional[str] = None) -> FuncToolResult:
        """AskMetrics must not depend on unrelated SQL or template grants."""
        return self._subject_tree(datasource, metrics_only=True)

    def _subject_tree(self, datasource: Optional[str], *, metrics_only: bool) -> FuncToolResult:
        try:
            routed = self._needs_subject_routing(datasource, self.metric_rag)
            if routed:
                metrics_entries = MetricRAG(self.agent_config, self.sub_agent_name, datasource).search_all_metrics(
                    select_fields=["name"]
                )
            else:
                metrics_entries = self._collect_metrics_entries()
            enriched_tree = {}
            _fill_subject_tree(enriched_tree, metrics_entries, "metrics")
            if not metrics_only:
                if routed:
                    sql_entries = ReferenceSqlRAG(
                        self.agent_config, self.sub_agent_name, datasource
                    ).search_all_reference_sql(select_fields=["name"])
                else:
                    sql_entries = self._collect_sql_entries()
                _fill_subject_tree(enriched_tree, sql_entries, "reference_sql")
                if not routed:
                    _fill_subject_tree(enriched_tree, self._collect_template_entries(), "reference_template")

            _normalize_subject_tree(enriched_tree)

            logger.debug(f"enriched_tree: {enriched_tree}")
            return FuncToolResult(result=enriched_tree)
        except ValueError as exc:
            return FuncToolResult(success=0, error=str(exc))
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.error(
                f"Failed to assemble domain taxonomy: {exc}",
            )
            return FuncToolResult(success=0, error=str(exc))

    def _collect_metrics_entries(self) -> List[Dict[str, Any]]:
        if not self.has_metrics:
            return []
        try:
            return self.metric_rag.search_all_metrics(select_fields=["name"])
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.warning("Failed to collect metrics taxonomy: %s", exc)
            return []

    def _collect_sql_entries(self) -> List[Dict[str, Any]]:
        if not self.has_reference_sql:
            return []
        try:
            return self.reference_sql_store.search_all_reference_sql(select_fields=["name"])
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.warning("Failed to collect SQL taxonomy: %s", exc)
            return []

    def _collect_template_entries(self) -> List[Dict[str, Any]]:
        if not self.has_reference_templates:
            return []
        try:
            return self.reference_template_store.search_all_reference_templates(select_fields=["name"])
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.warning("Failed to collect reference template taxonomy: %s", exc)
            return []

    @mcp_tool(availability_check="has_metrics")
    @tool_contract(access="read", direct_call=True)
    def search_metrics(
        self,
        query_text: str,
        subject_path: Optional[List[str]] = None,
        top_n: int = 5,
        datasource: Optional[str] = None,
    ) -> FuncToolResult:
        """
        Search for business metrics and KPIs by logical name, display label or natural language.
        Prefer display label for users and use logical names in tool calls.

        Args:
            query_text: Natural language description of the metric (e.g., "revenue metrics", "conversion rates")
            subject_path: Optional subject hierarchy path (e.g., ['Finance', 'Revenue', 'Q1'])
            top_n: Maximum number of results to return (default 5)

            datasource: Selected data source. Omit to use the current data source.

        Returns:
            Matching metrics with their stored name, subject_path and scope_reference. Copy scope_reference
            into scoped_context.metrics for a selected metric. A null reference cannot be used for exact scope.
        """
        # Normalize null values from LLM
        subject_path = normalize_null(subject_path)
        try:
            store = self.metric_rag
            if self._needs_subject_routing(datasource, store):
                store = MetricRAG(self.agent_config, self.sub_agent_name, datasource)
            metrics = store.search_metrics(
                query_text=query_text,
                subject_path=subject_path,
                top_n=top_n,
            )
            logger.debug(f"result of search_metrics: {metrics}")
            results = []
            for metric in metrics:
                row = _semantic_result_row(metric)
                raw = row.pop("ai_context_json", None)
                if raw:
                    try:
                        context = json.loads(raw)
                    except (TypeError, ValueError):
                        context = None
                    if (isinstance(context, str) and context.strip()) or (isinstance(context, dict) and context):
                        row["ai_context"] = context
                row["scope_reference"] = format_scope_reference(
                    row.get("subject_path"), row.get("name"), field="metrics"
                )
                results.append(row)
            return FuncToolResult(success=1, error=None, result=results)
        except Exception as e:
            logger.error(f"Failed to search metrics for '{query_text}': {e}")
            return FuncToolResult(success=0, error=str(e))

    @mcp_tool(availability_check="has_reference_sql")
    @tool_contract(access="read", direct_call=True)
    def search_reference_sql(
        self,
        query_text: str,
        subject_path: Optional[List[str]] = None,
        top_n: int = 5,
        datasource: Optional[str] = None,
    ) -> FuncToolResult:
        """
        Search for reference SQL queries using natural language queries.
        Reuse a known subject path. Call `list_subject_tree` only when the requested
        lookup needs a subject path that is not already available in context.

        Args:
            query_text: The natural language query text representing the desired SQL intent.
            subject_path: Optional subject hierarchy path (e.g., ['Finance', 'Revenue', 'Q1'])
            top_n: The number of top results to return (default 5).

            datasource: Selected data source. Omit to use the current data source.

        Returns:
            FuncToolResult with list of matching entries, each containing:
                - 'name': Reference SQL name
                - 'sql': The SQL query text
                - 'summary': Brief description of what the SQL does
                - 'tags': Associated tags
        """
        # Normalize null values from LLM
        subject_path = normalize_null(subject_path)
        try:
            store = self.reference_sql_store
            if self._needs_subject_routing(datasource, store):
                store = ReferenceSqlRAG(self.agent_config, self.sub_agent_name, datasource)
            result = store.search_reference_sql(
                query_text=query_text,
                subject_path=subject_path,
                top_n=top_n,
                selected_fields=["name", "sql", "summary", "tags"],
            )
            return FuncToolResult(success=1, error=None, result=result)
        except Exception as e:
            logger.error(f"Failed to search reference SQL for `{query_text}`: {e}")
            return FuncToolResult(success=0, error=str(e))

    @mcp_tool(availability_check="has_reference_sql")
    @tool_contract(access="read", direct_call=True)
    def get_reference_sql(
        self, subject_path: List[str], name: str = "", datasource: Optional[str] = None
    ) -> FuncToolResult:
        """
        Get reference SQL detail by exact subject path and name.

        Args:
            subject_path: Subject hierarchy path (e.g., ['Finance', 'Revenue', 'Q1'])
            name: The exact name of the reference SQL intent.

            datasource: Selected data source. Omit to use the current data source.

        Returns:
            FuncToolResult with a single matching entry containing:
                - 'name': Reference SQL name
                - 'sql': The SQL query text
                - 'summary': Brief description of what the SQL does
                - 'tags': Associated tags
            Returns success=0 with error="No matched result" if not found.
        """
        # Normalize null values from LLM
        name = normalize_null(name) or ""
        try:
            store = self.reference_sql_store
            if self._needs_subject_routing(datasource, store):
                store = ReferenceSqlRAG(self.agent_config, self.sub_agent_name, datasource)
            result = store.get_reference_sql_detail(
                subject_path=subject_path, name=name, selected_fields=["name", "sql", "summary", "tags"]
            )
            if len(result) > 0:
                return FuncToolResult(success=1, error=None, result=result[0])
            return FuncToolResult(success=0, error="No matched result", result=None)
        except Exception as e:
            logger.error(f"Failed to get reference SQL for `{'/'.join(subject_path)}/{name}`: {e}")
            return FuncToolResult(success=0, error=str(e))

    @mcp_tool(availability_check="has_semantic_objects")
    @tool_contract(access="read", direct_call=True)
    def search_semantic_objects(
        self,
        query_text: str,
        kinds: Optional[List[str]] = None,
        top_n: int = 5,
    ) -> FuncToolResult:
        """
        Search modelled datasets, fields and relationships by description or display label.
        Prefer display label for users and use logical names in tool calls.

        Args:
            query_text: Natural language query describing what you're looking for
            kinds: List of object kinds to filter by. Options: ["dataset", "field", "relationship"].
                   If None, searches all kinds. The older `table` / `column` / `entity` names
                   still work. Metrics are not in this store — use `search_metrics` for those.
            top_n: Maximum number of results to return (default 5)

        Returns:
            FuncToolResult with list of matching objects, most relevant first, each containing:
                - kind: Type of object ("dataset", "field" or "relationship")
                - name: Object name
                - description: Detailed description
                - dataset_name: The dataset the object belongs to
        """
        # Normalize null values from LLM
        kinds = normalize_null(kinds)
        try:
            results = self.semantic_rag.list_objects(
                query_text=query_text,
                kinds=kinds,
                top_n=top_n,
            )
        except MetricKindNotHere as e:
            return FuncToolResult(success=0, error=str(e), result=None)
        except Exception as e:
            logger.error(f"Failed to search semantic objects for '{query_text}': {str(e)}")
            return FuncToolResult(success=0, error=str(e))

        logger.debug(f"search_semantic_objects returned {len(results)} object(s)")
        return FuncToolResult(success=1, error=None, result=[_semantic_result_row(row) for row in results])


def _semantic_result_row(source: Dict[str, Any]) -> Dict[str, Any]:
    row = dict(source)
    if display_name := normalize_display_name(row.pop("display_name", None)):
        row["display_name"] = display_name
    return row


def _fill_subject_tree(
    enriched_tree: Dict[str, Any],
    entries: List[Dict[str, Any]],
    entry_type: Literal["metrics", "reference_sql", "reference_template"],
):
    for item in entries:
        subject_path = item.get("subject_path")
        if not subject_path:
            logger.warning("No subject path found, skipping")
            continue
        leaf = enriched_tree
        for layer in subject_path:
            leaf = leaf.setdefault(layer, {})
        leaf.setdefault(entry_type, set()).add(item["name"])


def _normalize_subject_tree(enriched_tree: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in enriched_tree.items():
        if key in ("metrics", "reference_sql", "reference_template"):
            if isinstance(value, set):
                enriched_tree[key] = sorted(value)
        elif isinstance(value, dict):
            _normalize_subject_tree(value)
    return enriched_tree
