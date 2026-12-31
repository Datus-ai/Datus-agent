# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Semantic Function Tools

Provides unified interface to semantic layer services through runtimes.
All public semantic tools require a successfully initialized semantic runtime.
"""

import hashlib
import json
import weakref
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Mapping, Optional, Tuple

from agents import Tool
from pydantic import BaseModel

from datus.configuration.agent_config import (
    AgentConfig,
    _apply_runtime_db_context_to_dosi_profile,
    _db_config_to_dosi_profile,
)
from datus.storage.metric.store import MetricRAG, normalize_metric_name
from datus.storage.rag_scope import subject_datasources, validate_subject_datasource
from datus.tools.db_impersonation import (
    configured_datasource,
    current_db_impersonation,
    resolve_datasource_impersonation,
)
from datus.tools.func_tool.base import (
    FuncToolResult,
    QueryToolResult,
    normalize_null,
)
from datus.tools.func_tool.dosi_tools import DosiTools
from datus.tools.func_tool.generation_evidence import GenerationEvidence
from datus.tools.registry.dosi_catalog import (
    DOSI_MCP_GROUPS,
    DOSI_METRIC_GROUPS,
    DosiTool,
    dosi_tool_names,
    dosi_tools,
)
from datus.tools.semantic_tools.dosi import DosiConfig, DosiRuntime
from datus.tools.semantic_tools.dosi.engine import (
    CatalogSignature,
    EngineRegistry,
    PathAllowed,
    confirm_no_model_files,
    has_model_files,
)
from datus.tools.semantic_tools.exceptions import AmbiguousSemanticCatalogError, NoSemanticModelFilesError
from datus.tools.semantic_tools.models import MetricDefinition, ValidationIssue
from datus.tools.semantic_tools.paging import (
    metric_catalog_paging,
)
from datus.tools.semantic_tools.public_paths import SemanticPaths
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.loggings import get_logger
from datus.utils.mcp_decorators import MCPToolConfig, mcp_tool_class
from datus.utils.sql_utils import table_name_field_order

logger = get_logger(__name__)


NO_METRICS_PRESENT_MESSAGE = "No metrics present in the model."


def _normalize_metric_metadata(raw) -> dict:
    """Keep runtime-provided metric metadata only when it is tool-safe."""
    if not isinstance(raw, dict):
        return {}

    safe_metadata = {}
    for key, value in raw.items():
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            continue
        safe_metadata[str(key)] = value
    return safe_metadata


def _normalize_dataset_names(raw: Any) -> List[str]:
    """Dataset names a runtime reports for a metric, as a list of non-empty strings.

    A lone string names one dataset; iterating it would yield characters. Only
    string entries are kept — coercing anything else would invent names like
    "None" that a policy could match on.
    """
    if isinstance(raw, str):
        name = raw.strip()
        return [name] if name else []
    if isinstance(raw, (list, tuple, set)):
        return [item.strip() for item in raw if isinstance(item, str) and item.strip()]
    return []


def _one_line(text: Any) -> str:
    """``text`` on one line: an authored expression keeps its tokens, not its
    line breaks and indentation."""
    return " ".join(str(text).split())


def _normalize_name_list(value) -> List[str]:
    """Normalize LLM-provided string/list arguments into a clean list of names."""
    value = normalize_null(value)
    if value is None:
        return []
    if isinstance(value, str):
        candidates = [value]
    elif isinstance(value, (list, tuple, set)):
        candidates = list(value)
    else:
        candidates = [value]

    names = []
    for candidate in candidates:
        candidate = normalize_null(candidate)
        if candidate is None:
            continue
        text = str(candidate).strip()
        if text:
            names.append(text)
    return names


_TIME_GRANULARITY_ORDER = ("day", "week", "month", "quarter", "year")
_TIME_GRANULARITIES = set(_TIME_GRANULARITY_ORDER)


def extract_time_query_capabilities(raw_dimensions) -> Dict[str, Any]:
    """Extract the metric-level time contract carried by the runtime's dimensions."""
    candidates = []
    for dimension in raw_dimensions or []:
        if isinstance(dimension, dict):
            name = dimension.get("name")
            is_primary_time = dimension.get("is_primary_time")
            raw_granularities = dimension.get("time_granularities")
        else:
            name = getattr(dimension, "name", None)
            is_primary_time = getattr(dimension, "is_primary_time", None)
            raw_granularities = getattr(dimension, "time_granularities", None)

        granularities = {
            str(granularity).strip().lower()
            for granularity in _normalize_name_list(raw_granularities)
            if str(granularity).strip().lower() in _TIME_GRANULARITIES
        }
        ordered_granularities = [granularity for granularity in _TIME_GRANULARITY_ORDER if granularity in granularities]
        if name and (is_primary_time or ordered_granularities):
            candidates.append(
                (
                    bool(is_primary_time),
                    str(name),
                    ordered_granularities,
                )
            )

    if not candidates:
        return {"time_dimension": None, "time_granularities": []}

    _, time_dimension, time_granularities = next(
        (candidate for candidate in candidates if candidate[0]),
        candidates[0],
    )
    return {
        "time_dimension": time_dimension,
        "time_granularities": time_granularities,
    }


def _serialize_validation_issue(issue) -> dict:
    if hasattr(issue, "model_dump"):
        issue_data = issue.model_dump(mode="json")
        if isinstance(issue, ValidationIssue) and issue.repair_hint:
            issue_data["message"] = issue.message.removesuffix(f" | {issue.repair_hint}")
            issue_data["hint"] = issue.repair_hint
    else:
        issue_data = {"severity": "error", "message": str(issue)}

    severity = issue_data.get("severity")
    if severity is not None:
        issue_data["severity"] = str(severity).lower()
    return issue_data


def _is_no_metrics_present_issue(issue: dict) -> bool:
    # MetricFlow exposed this uncoded error both as plain text and as a serialized validation issue.
    if issue.get("severity") != "error" or issue.get("code"):
        return False
    return issue.get("message") in (
        NO_METRICS_PRESENT_MESSAGE,
        f"message='{NO_METRICS_PRESENT_MESSAGE}' context=None",
    )


def _validation_has_errors(issues: List[dict]) -> bool:
    return any(str(issue.get("severity") or "").lower() == "error" for issue in issues)


class _CompactValidationIssue(BaseModel):
    """Bounded validation issue returned by the semantic tool."""

    severity: str
    message: str
    location: Any | None = None


def _compact_validation_issues(
    issues: List[dict],
    *,
    limit: int = 8,
    message_limit: int = 600,
) -> List[_CompactValidationIssue]:
    """Keep validation tool output bounded while full details remain in logs."""
    compact: List[_CompactValidationIssue] = []
    for issue in issues[:limit]:
        message = str(issue.get("message") or "").strip()
        hint = issue.get("hint")
        suffix = f" | {hint}" if hint else ""
        # Reserve up to half for the cause. Either part can use any space the other doesn't need.
        hint_limit = message_limit - min(len(message), message_limit // 2)
        if len(suffix) > hint_limit:
            suffix = suffix[: max(0, hint_limit - 3)] + "..."[:hint_limit]
        detail_limit = message_limit - len(suffix)
        if len(message) > detail_limit:
            message = f"{message[:detail_limit]}... [truncated]"
        compact.append(
            _CompactValidationIssue(
                severity=str(issue.get("severity") or "error").lower(),
                message=message + suffix,
                location=issue.get("location"),
            )
        )
    if len(issues) > limit:
        compact.append(
            _CompactValidationIssue(
                severity="warning",
                message=f"{len(issues) - limit} additional validation issue(s) omitted; see logs for details.",
            )
        )
    return compact


def _format_validation_error(issues: List[dict]) -> str:
    errors = [issue for issue in issues if issue.get("severity") == "error"]
    if not errors:
        return "Semantic validation failed"
    first = _one_line(errors[0].get("message") or "")
    if len(first) > 120:
        first = first[:120].rstrip() + "..."
    summary = f"{len(errors)} validation errors"
    return f"{summary}: {first}" if first else summary


def _mcp_tool(tool: DosiTool, *, named: bool = False) -> Tuple[str, Callable[..., FuncToolResult], MCPToolConfig]:
    from dosi_engine import CancellationToken

    def call(self: "SemanticTools", cancellation=None, /, **arguments: Any) -> FuncToolResult:
        return self.engine_tools().call(tool.name, arguments, named=named, cancellation=cancellation)

    call.__name__ = tool.name
    call.__doc__ = tool.description
    return tool.name, call, MCPToolConfig(input_schema=tool.input_schema, cancellation_factory=CancellationToken)


def _run_async(coro):
    """
    Run async coroutine safely, handling both sync and async contexts.

    Delegates to the centralized run_async utility which handles:
    - Deadlock prevention for nested calls
    - Proper event loop management
    - Timeout support
    - Improved error handling

    Args:
        coro: Coroutine to run

    Returns:
        Result of the coroutine
    """
    from datus.utils.async_utils import run_async

    return run_async(coro)


@mcp_tool_class(
    name="semantic_tool",
    availability_property="has_semantic_tools",
)
class SemanticTools:
    """Function tool wrapper for semantic layer operations."""

    permission_category: str = "semantic_tools"

    @classmethod
    def all_tools_name(cls) -> List[str]:
        """The tools a configuration may name."""
        return dosi_tool_names()

    @classmethod
    def declared_mcp_tools(cls) -> List[Tuple[str, Callable[..., FuncToolResult], MCPToolConfig]]:
        """The engine's tools of an MCP server. Its callers are granted metrics, and no other data."""
        tools = dosi_tools()
        return [_mcp_tool(tools[name]) for name in dosi_tool_names(DOSI_MCP_GROUPS) if not tools[name].exceeds_metrics]

    def configured_mcp_tools(self) -> List[Tuple[str, Callable[..., FuncToolResult], MCPToolConfig]]:
        """The tools an MCP server of this sub-agent offers because its ``tools`` name them."""
        config = self._subagent_scope_config()
        names = set(config.tool_list) if config else set()
        listed = {name for name, _, _ in self.declared_mcp_tools()}
        return [
            _mcp_tool(tool, named=True)
            for tool in dosi_tools().values()
            if tool.tool_id in names and tool.name not in listed and self.function_tool(tool.name) is not None
        ]

    @classmethod
    def create_dynamic(cls, agent_config: AgentConfig, sub_agent_name: Optional[str] = None) -> "SemanticTools":
        """Create a SemanticTools instance for an MCP server."""
        return cls(agent_config, sub_agent_name=sub_agent_name, tool_groups=DOSI_MCP_GROUPS, metrics_only=True)

    @classmethod
    def create_static(
        cls,
        agent_config: AgentConfig,
        sub_agent_name: Optional[str] = None,
        database_name: Optional[str] = None,
    ) -> "SemanticTools":
        """Create a SemanticTools instance for static MCP mode (``database_name`` is unused)."""
        return cls.create_dynamic(agent_config, sub_agent_name=sub_agent_name)

    def __init__(
        self,
        agent_config: AgentConfig,
        sub_agent_name: Optional[str] = None,
        generation_evidence: Optional[GenerationEvidence] = None,
        runtime_db_context_provider: Optional[Callable[[], Mapping[str, Any]]] = None,
        semantic_model_path_provider: Optional[Callable[[], Optional[str]]] = None,
        semantic_metric_names_provider: Optional[Callable[[], Optional[List[str]]]] = None,
        ontology_enabled: bool = False,
        tool_groups: Iterable[str] = DOSI_METRIC_GROUPS,
        metrics_only: bool = False,
        policy_context_provider: Optional[Callable[[], Mapping[str, Any]]] = None,
        initialize_runtime: bool = True,
        enforce_metric_scope: bool = False,
        path_allowed: PathAllowed | None = None,
        artifact_live_path: Callable[[Path], Path] | None = None,
        live_project_root: str | None = None,
        target_revision_provider: Callable[[], tuple[str, str] | None] | None = None,
        authoring_precondition: Callable[..., FuncToolResult | None] | None = None,
    ):
        """
        Initialize semantic function tool.

        Args:
            agent_config: Agent configuration
            sub_agent_name: Optional sub-agent name for scoped storage
            generation_evidence: Optional shared tracker for host validation
                publish-gate evidence.
            runtime_db_context_provider: Optional callback that returns the per-turn datasource/catalog/database/schema
                context used to initialize the semantic runtime.
            semantic_model_path_provider: Optional callback that returns the exact
                request-local semantic model selected for authoring or validation.
            semantic_metric_names_provider: Optional callback returning the
                present touched metrics that require compiled publish evidence.
            policy_context_provider: Trusted request-local policy context for
                native compilation; defaults to the context on agent_config.
            ontology_enabled: Load the project's Apache Ossie ontologies
                (``subject/ontology/``) through the mapping documents that
                bind them to this datasource's models and expose the ontology tools. Off for every agent that
                does not ask for it. Mapping documents there say which model
                each ontology binds.
            initialize_runtime: Initialize native engines during construction. Authoring nodes
                retain this default; chat can defer initialization until its first metric call.
            enforce_metric_scope: Restrict executable metric names to the configured
                metric subject scope, independently of native database policies.
        """
        self.agent_config = agent_config
        self.sub_agent_name = sub_agent_name
        self._enforce_metric_scope = enforce_metric_scope
        self.generation_evidence = generation_evidence
        self._runtime_db_context_provider = runtime_db_context_provider
        self._path_allowed = path_allowed
        self._artifact_live_path = artifact_live_path
        self._live_project_root = live_project_root
        self._paths = SemanticPaths(getattr(agent_config, "project_root", None), live_project_root)
        self._target_revision_provider = target_revision_provider
        self._authoring_precondition = authoring_precondition
        self._semantic_model_path_provider = semantic_model_path_provider
        self._semantic_metric_names_provider = semantic_metric_names_provider
        self._policy_context_provider = policy_context_provider
        self._policy_metadata_managers = {}
        self.tool_groups = tuple(tool_groups)
        self._metrics_only = metrics_only
        self.ontology_enabled = ontology_enabled or "ontology" in self.tool_groups
        self._runtime_db_context_static: Dict[str, str] = {}
        self._runtime_db_context_static_set = False

        # The semantic runtime remains the source of executable metric definitions.
        # list_metrics reads the KB only for navigation paths shared with
        # ContextSearchTools.list_subject_tree; ContextSearchTools owns RAG discovery.
        self.metric_rag = MetricRAG(agent_config, sub_agent_name)
        self._metric_scope_key = None
        # Load the runtime lazily.
        self._runtime: Optional[DosiRuntime] = None
        self._runtime_load_error: Optional[str] = None
        self._runtime_context_key: Optional[Tuple[str, ...]] = None
        # Authoring nodes need engines initialized before model file tools run.
        # Chat only reads metrics and can wait until a metric tool needs them.
        if initialize_runtime:
            _ = self.runtime

    MODEL_FREE_READS_VERSION = 1

    def _subagent_scope_config(self):
        from datus.schemas.agent_models import SubAgentConfig

        if not getattr(self, "sub_agent_name", None):
            return None
        raw = self.agent_config.sub_agent_config(self.sub_agent_name)
        return SubAgentConfig.model_validate(raw) if raw else None

    def _grouped_subjects(self):
        config = self._subagent_scope_config()
        return config.scoped_context.subjects_by_datasource if config and config.scoped_context else None

    def _query_datasource(self):
        return self._runtime_db_context().get("datasource") or self.agent_config.current_datasource

    def _check_authoring_target(
        self, tool: str, datasource: str | None = None, *, semantic_model_file: str = ""
    ) -> FuncToolResult | None:
        check = getattr(self, "_authoring_precondition", None)
        if check is not None:
            refusal = check(tool, datasource or self._query_datasource(), semantic_model_file=semantic_model_file)
            if refusal or semantic_model_file or self._selected_semantic_model_path():
                return refusal
            # The authoring session must reject ambiguous draft ownership even for a browse call.
            if tool in dosi_tools():
                try:
                    runtime = self._for_datasource(datasource).runtime if datasource else self.runtime
                    if runtime is not None:
                        runtime.metric_artifact_paths()
                except NoSemanticModelFilesError:
                    pass
                except AmbiguousSemanticCatalogError as exc:
                    return FuncToolResult(
                        success=0, error=self._paths.diagnostic(str(exc)), result=self._catalog_error(exc)
                    )
            return None
        if semantic_model_file and tool != "validate":
            return FuncToolResult(success=0, error="semantic_model_file requires a semantic authoring session")
        return None

    def _for_datasource(self, datasource: str):
        """Keep the per-call runtime and storage routers isolated from sibling tool calls."""
        from copy import copy

        current = self._query_datasource()
        if (
            datasource != current
            and getattr(self, "_authoring_precondition", None)
            and self._selected_semantic_model_path()
        ):
            raise ValueError("Use the selected semantic model's active datasource.")
        validate_subject_datasource(
            self.agent_config, getattr(self, "sub_agent_name", None), datasource=datasource, current_datasource=current
        )
        if datasource == current:
            return self
        routed = copy(self)
        routed._runtime_db_context_provider = None
        routed._semantic_model_path_provider = None
        routed._semantic_metric_names_provider = None
        routed._metric_scope_key = None
        routed.set_runtime_db_context({"datasource": datasource})
        return routed

    def _has_metric_scope(self, *, enforce: bool = False) -> bool:
        config = self._subagent_scope_config()
        scope = config.scoped_context if config else None
        grouped = scope.subjects_by_datasource if scope else None
        metrics = scope.metrics if scope else None
        if grouped is None and not getattr(self, "_enforce_metric_scope", False) and not (enforce and metrics):
            return False
        datasource = self._runtime_db_context().get("datasource") or self.agent_config.current_datasource
        if grouped is not None:
            if datasource not in grouped or datasource not in self.agent_config.services.datasources:
                raise ValueError(f"Datasource '{datasource}' is outside the subject scope.")
            metrics = (
                tuple(item.model_dump_json() for item in grouped[datasource]),
                (scope.legacy_subjects_by_datasource or {}).get(datasource),
            )
        key = (datasource, metrics, config.scoped_kb_path if config else None)
        if getattr(self, "_metric_scope_key", None) != key:
            # RAG filters are constructed once; do not reuse a formerly unscoped
            # projection after a host narrows the agent's scope.
            self.metric_rag = MetricRAG(self.agent_config, self.sub_agent_name, datasource_id=datasource)
            self._metric_scope_key = key
        if grouped is not None and (scope.legacy_subjects_by_datasource or {}).get(datasource) == "":
            return False
        return bool(metrics)

    def limits_metrics(self) -> bool:
        """Whether this agent is granted some metrics and no more, enforced per query or not."""
        config = self._subagent_scope_config()
        scope = config.scoped_context if config else None
        if scope is None:
            return False
        if scope.subjects_by_datasource is not None:
            # A historical empty selection stands for the whole data source.
            return (scope.legacy_subjects_by_datasource or {}).get(self._query_datasource()) != ""
        return bool(scope.metrics)

    def granted_metrics(self) -> Optional[List[str]]:
        """The metrics this agent is granted, named as their models name them; ``None`` for all."""
        if not self._has_metric_scope(enforce=True):
            return None
        return sorted({name for name, _ in self._metric_subject_rows()})

    def limits_tables(self) -> bool:
        """Whether this agent may read only some tables of the current data source, or none."""
        config = self._subagent_scope_config()
        scope = config.scoped_context if config else None
        if scope is None:
            return False
        if scope.tables_by_datasource is not None:
            tables = scope.tables_by_datasource.get(self._query_datasource(), "")
        elif scope.tables:
            tables = scope.tables
        else:
            return False
        return "*" not in {token.strip() for token in tables.replace("\n", ",").split(",")}

    def readable_datasources(self) -> List[str]:
        """The data sources whose models this agent may see."""
        sources, _ = subject_datasources(self.agent_config, self.sub_agent_name, self._query_datasource())
        return sorted(sources)

    def metric_scope_signature(self, datasource: str | None) -> tuple[str, ...] | None:
        """Identify authorized metric names for repeat tracking when the KB scope changes."""
        try:
            routed = self._for_datasource(datasource) if datasource else self
            return (
                tuple(sorted(routed._metric_subject_paths(None, include_hidden=True)))
                if routed._has_metric_scope()
                else ()
            )
        except Exception:
            # The tool call reports scope verification failures through its normal error path.
            return None

    def _metric_metadata(self, names: list[str], *, model_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
        """Resolve authorized native rows once per live or frozen model."""
        from datus.tools.semantic_tools.dosi.engine import load_binding

        grants = self._metric_subject_paths(None, include_hidden=True) if self._has_metric_scope(enforce=True) else None
        owners = self.runtime.metric_artifact_paths() if model_path is None else {}
        by_file: dict[str | Path, set[str]] = {}
        for name in names:
            if owner := model_path or owners.get(name):
                by_file.setdefault(owner, set()).add(name)

        binding = load_binding()
        result = {}
        for owner, requested in by_file.items():
            workspace = binding.Workspace(owner)
            rows = workspace.engine(path=owner).metrics(include_hidden=True)
            # The KB supplies grants. Only Dosi can authorize inherited names
            # from their sources, including when a caller grants an alias alone.
            context = None
            if grants is not None:
                allowed = [row["name"] for row in rows if normalize_metric_name(row["name"]) in grants]
                context = binding.ToolContext(policy_required=False, only_metrics=allowed)
            for row in rows:
                name = row["name"]
                if name not in requested:
                    continue
                if context is not None and workspace.call_tool("get_metric", {"name": name}, context=context).is_error:
                    continue
                result[name] = row
        return result

    def _check_metric_scope(
        self, names: List[str], *, model_path: str | Path | None = None
    ) -> Optional[FuncToolResult]:
        try:
            if not self._has_metric_scope():
                return None
            if set(names) <= self._metric_metadata(names, model_path=model_path).keys():
                return None
            return FuncToolResult(
                success=0,
                error="Requested metric is outside this agent's configured metric scope.",
                result={"code": "metric_outside_scope"},
            )
        except Exception as exc:
            logger.warning("Could not verify configured metric scope: %s", exc)
            runtime = self.runtime if isinstance(exc, NoSemanticModelFilesError) else None
            return FuncToolResult(
                success=0,
                error="Configured metric scope could not be verified.",
                result=self._catalog_error(exc, runtime),
            )

    @staticmethod
    def _policy_scope(bound: Any) -> str:
        if bound is None:
            return "unprotected"
        return hashlib.sha256((bound.snapshot_json + bound.context_json).encode()).hexdigest()

    def read_scope(self, bound: Any) -> Optional[str]:
        """Identify what a call may read now, under the policy ``bound`` to its connection."""
        native_scope = self._policy_scope(bound)
        datasource = self._query_datasource()
        config = configured_datasource(self.agent_config, datasource)
        warehouse = resolve_datasource_impersonation(config, datasource, current_db_impersonation())
        grouped = self._grouped_subjects()
        metric_scope = getattr(self, "_enforce_metric_scope", False) or grouped is not None
        revision_provider = getattr(self, "_target_revision_provider", None)
        revision = revision_provider() if revision_provider is not None else None
        if warehouse is None and grouped is None and not metric_scope and revision_provider is None:
            return native_scope
        if grouped is not None and (
            datasource not in grouped or datasource not in self.agent_config.services.datasources
        ):
            raise ValueError(f"Datasource '{datasource}' is outside the subject scope.")
        identity = [
            native_scope,
            datasource if grouped is not None or warehouse is not None else None,
            self._runtime_db_context(),
            revision,
        ]
        if warehouse is not None:
            identity.extend((config.datasource_id, warehouse.mode, warehouse.target))
        if metric_scope:
            from datus_storage_base.conditions import build_where

            self._has_metric_scope()
            condition = self.metric_rag._sub_agent_filter
            identity.extend((self._metric_scope_key, build_where(condition) if condition is not None else ""))
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def metric_datasets(self) -> Optional[Dict[str, List[str]]]:
        """Metric name -> datasets it reads, for the tool-transformer context.

        ``None`` when no runtime is configured; ``{}`` when the catalog is empty.
        Consumers treat a name missing from the map as "no such metric", so every
        page is read. Result is fresh on each call, making a metric added after a
        model reload visible.
        """
        runtime = self.runtime
        if runtime is None:
            return None

        lightweight = getattr(runtime, "metric_datasets", None)
        if callable(lightweight):
            reported = _run_async(lightweight())
            if not isinstance(reported, Mapping):
                logger.warning(
                    "Runtime metric_datasets returned %s; reporting the mapping as unavailable.",
                    type(reported).__name__,
                )
                return None
            mapping = {}
            for name, datasets in reported.items():
                metric_name = str(name or "").strip()
                if metric_name:
                    mapping[metric_name] = _normalize_dataset_names(datasets)
            return mapping

        page_size, max_pages = self._metric_catalog_paging()

        def read_page(offset: int) -> List[MetricDefinition]:
            try:
                page = _run_async(runtime.list_metrics(limit=page_size, offset=offset, include_hidden=True))
            except TypeError as exc:
                if "unexpected keyword argument 'include_hidden'" not in str(exc):
                    raise
                page = _run_async(runtime.list_metrics(limit=page_size, offset=offset))
            return list(page)

        mapping: Dict[str, List[str]] = {}
        offset = 0
        for _ in range(max_pages):
            page = read_page(offset)
            if not page:
                return mapping
            for metric in page:
                name = str(getattr(metric, "name", "") or "")
                if not name:
                    continue
                metadata = _normalize_metric_metadata(getattr(metric, "metadata", None))
                mapping[name] = _normalize_dataset_names(metadata.get("datasets"))
            offset += len(page)

        # A catalog that fills the bound exactly is complete; one more request tells them apart.
        if not read_page(offset):
            return mapping

        logger.warning(
            "Metric catalog still returning rows after %d pages; reporting the mapping as unavailable.",
            max_pages,
        )
        return None

    def _metric_catalog_paging(self) -> Tuple[int, int]:
        """Page size and page cap for Dosi catalog scans."""
        return metric_catalog_paging()

    def _semantic_model_artifact_evidence(self, semantic_model_name: str) -> Dict[str, str]:
        """Return exact Ossie artifact identity for target-bound validation evidence."""
        if not semantic_model_name:
            return {}
        try:
            from datus.agent.node.semantic_authoring import discover_osi_semantic_models

            matches = [
                model
                for model in discover_osi_semantic_models(self.agent_config)
                if str(model.get("semantic_model_name") or "") == semantic_model_name
            ]
            if len(matches) != 1:
                return {}
            path = Path(str(matches[0]["absolute_path"])).expanduser().resolve(strict=True)
            return {
                "semantic_model_name": semantic_model_name,
                "semantic_model_file": str(path),
                "semantic_model_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        except (KeyError, OSError, RuntimeError):
            return {}

    @staticmethod
    def _normalize_runtime_db_context(runtime_db_context: Optional[Mapping[str, Any]]) -> Dict[str, str]:
        if not runtime_db_context:
            return {}

        normalized: Dict[str, str] = {}
        for key in (
            "datasource",
            "catalog",
            "catalog_name",
            "database",
            "database_name",
            "schema",
            "db_schema",
            "schema_name",
        ):
            value = runtime_db_context.get(key)
            if value is None:
                continue
            text = value.strip() if isinstance(value, str) else str(value).strip()
            normalized[key] = text

        if "catalog" not in normalized and "catalog_name" in normalized:
            normalized["catalog"] = normalized["catalog_name"]
        if "database" not in normalized and "database_name" in normalized:
            normalized["database"] = normalized["database_name"]
        if "schema" not in normalized:
            if "db_schema" in normalized:
                normalized["schema"] = normalized["db_schema"]
            elif "schema_name" in normalized:
                normalized["schema"] = normalized["schema_name"]
        return normalized

    def invalidate_runtime(self) -> None:
        """Discard runtime state when the visible model set changes."""
        self._runtime = None
        self._runtime_context_key = None
        self._runtime_load_error = None

    def set_runtime_db_context(self, runtime_db_context: Optional[Mapping[str, Any]]) -> None:
        """Set a static runtime DB context and invalidate any runtime built for the old context."""
        normalized = self._normalize_runtime_db_context(runtime_db_context)
        if normalized == self._runtime_db_context_static and self._runtime_db_context_static_set:
            return
        self._runtime_db_context_static = normalized
        self._runtime_db_context_static_set = True
        self._runtime = None
        self._runtime_context_key = None

    def _runtime_db_context(self) -> Dict[str, str]:
        if callable(self._runtime_db_context_provider):
            try:
                return self._normalize_runtime_db_context(self._runtime_db_context_provider())
            except Exception as e:
                logger.debug("Failed to resolve runtime DB context for semantic runtime: %s", e)
                return {}
        if self._runtime_db_context_static_set:
            return dict(self._runtime_db_context_static)
        runtime_context_getter = getattr(self.agent_config, "runtime_db_context", None)
        if callable(runtime_context_getter):
            try:
                return self._normalize_runtime_db_context(runtime_context_getter())
            except Exception as e:
                logger.debug("Failed to resolve AgentConfig runtime DB context for semantic runtime: %s", e)
        return {}

    def _selected_semantic_model_path(self) -> str:
        if not callable(self._semantic_model_path_provider):
            return ""
        try:
            return str(self._semantic_model_path_provider() or "").strip()
        except Exception as e:
            logger.debug("Failed to resolve the selected semantic model path: %s", e)
            return ""

    def _extract_db_config(self, datasource: str) -> Optional[dict]:
        """Extract db_config dict from the selected database config."""
        try:
            db_config_obj = self.agent_config.current_db_config(datasource)
        except Exception:
            return None
        return _db_config_to_dosi_profile(db_config_obj)

    def _query_execution_context(self, runtime) -> Dict[str, str]:
        """Capture the configuration of the runtime executing this query."""
        return self.execution_context(getattr(runtime, "config", None))

    def execution_context(self, config: Optional[DosiConfig]) -> Dict[str, str]:
        """The database a query of ``config`` runs on, without its secrets."""
        from datus.schemas.database_context import DatabaseExecutionContext

        profile = getattr(config, "db_config", None)
        if isinstance(profile, Mapping):
            datasource = getattr(config, "datasource", None) or getattr(config, "connection", None)
            if not isinstance(datasource, str) or not datasource:
                datasource = self._runtime_db_context().get("datasource") or self.agent_config.current_datasource
            return DatabaseExecutionContext.from_mapping({**profile, "datasource": datasource}).to_dict(
                include_empty=True
            )
        return self._runtime_db_context()

    def runtime_connection_config(self, runtime_db_context: Optional[Dict[str, str]] = None) -> DosiConfig:
        """Build the request's connection profile without discovering project models."""
        if runtime_db_context is None:
            runtime_db_context = self._runtime_db_context()
        datasource = runtime_db_context.get("datasource") or self.agent_config.current_datasource
        db_config = _apply_runtime_db_context_to_dosi_profile(self._extract_db_config(datasource), runtime_db_context)
        return DosiConfig(
            datasource=datasource,
            db_config=db_config,
            timeout_seconds=float((db_config or {}).get("timeout_seconds", 30)),
        )

    def _dosi_config(self, runtime_db_context: dict[str, str]) -> DosiConfig:
        datasource = runtime_db_context.get("datasource") or self.agent_config.current_datasource
        model_path = self._selected_semantic_model_path()
        config = self.runtime_connection_config(runtime_db_context).model_copy(
            update={
                "semantic_models_path": str(self.agent_config.path_manager.semantic_models_dir / datasource),
                "semantic_model_path": model_path or None,
            }
        )
        if self.ontology_enabled or (not model_path and not has_model_files(config, path_allowed=self._path_allowed)):
            config = config.model_copy(update={"ontology_dir": str(self.agent_config.path_manager.ontology_dir)})
        return config

    def visible_catalog_version(self, datasource: str | None) -> tuple[str, CatalogSignature]:
        """Return a catalog version without compiling metrics or connecting to the warehouse."""
        routed = self._for_datasource(datasource) if datasource else self
        context = routed._runtime_db_context()
        config = routed._dosi_config(context)
        return json.dumps(context, sort_keys=True), EngineRegistry(
            config, path_allowed=routed._path_allowed
        ).catalog_signature()

    @property
    def runtime(self) -> Optional[DosiRuntime]:
        """Load the embedded Dosi runtime for the current datasource/model."""
        try:
            runtime_db_context = self._runtime_db_context()
            datasource = runtime_db_context.get("datasource") or self.agent_config.current_datasource
            semantic_model_path = self._selected_semantic_model_path()
            context_key = (
                datasource or "",
                runtime_db_context.get("catalog", ""),
                runtime_db_context.get("database", ""),
                runtime_db_context.get("schema", ""),
                semantic_model_path,
            )
            if self._runtime is not None:
                if self._runtime_context_key is None or self._runtime_context_key == context_key:
                    return self._runtime
                self._runtime = None
                self._runtime_context_key = None

            self._runtime = DosiRuntime(
                self._dosi_config(runtime_db_context),
                read_policy_provider=self._bind_dosi_read,
                path_allowed=self._path_allowed,
            )
            self._runtime.initialize()
            self._runtime_context_key = context_key
            self._runtime_load_error = None
            logger.info("Loaded Dosi runtime for datasource %s", datasource)
        except Exception as e:
            logger.warning("Failed to load Dosi runtime: %s", e)
            self._runtime_load_error = self._paths.diagnostic(str(e))
            self._runtime = None
            self._runtime_context_key = None
        return self._runtime

    def _policy_context(self) -> Dict[str, Any]:
        context = (
            self._policy_context_provider()
            if self._policy_context_provider is not None
            else getattr(self.agent_config, "policy_context", None)
        )
        if context is None:
            return {}
        if not isinstance(context, Mapping):
            raise DatusException(ErrorCode.POLICY_DENIED, message="Policy context must be a mapping")
        return dict(context)

    def requires_bound_read(self) -> bool:
        """Whether reads of the current data source have to be held to a policy."""
        from datus.tools.policy_runtime import PolicyRuntime

        return bool(
            PolicyRuntime(self.agent_config).requires_bound_read(
                self._policy_context(), datasource=self._query_datasource()
            )
        )

    def _bind_dosi_read(self):
        """The policy bound to the current connection; ``None`` only where none is required."""
        from datus.tools.db_tools.connection_scope import ImpersonatedMetadataConnector
        from datus.tools.db_tools.db_manager import DBManager, db_manager_instance
        from datus.tools.policy_runtime import PolicyRuntime

        runtime = PolicyRuntime(self.agent_config)
        context = self._policy_context()
        current = self._runtime_db_context()
        datasource = current.get("datasource") or self.agent_config.current_datasource
        if not runtime.requires_bound_read(context, datasource=datasource):
            return None
        config = self.agent_config.datasource_configs.get(datasource)
        identity = resolve_datasource_impersonation(config, datasource, current_db_impersonation())
        if getattr(config, "type", "") == "databricks" and any(k in current for k in ("catalog", "schema")):
            scope = config.schema_execution_context(datasource, current.get("catalog"), current.get("schema"))
            if scope not in self._policy_metadata_managers:
                scoped_manager = DBManager({datasource: config})
                scoped = scoped_manager.get_conn(datasource, context=scope)
                self._policy_metadata_managers[scope] = (scoped_manager, scoped)
                weakref.finalize(self, scoped_manager.close)
            connector = self._policy_metadata_managers[scope][1]
        else:
            manager = db_manager_instance(self.agent_config.datasource_configs)
            connector = manager.get_conn(datasource, current.get("database", ""))
            # File-backed connections must retain the live session's attachments
            # and temporary objects. Server metadata uses an isolated connector
            # when the request selects a catalog/schema, including ask_metrics
            # turns which do not mount a database tool to switch the shared one.
            if connector.dialect not in {"sqlite", "duckdb"} and any(current.get(k) for k in ("catalog", "schema")):
                key = (datasource, current.get("catalog", ""), current.get("database", ""), current.get("schema", ""))
                if key not in self._policy_metadata_managers:
                    config = self.agent_config.datasource_configs[datasource]
                    overrides = {k: current[k] for k in ("catalog", "schema") if current.get(k)}
                    extra = dict(config.extra or {})
                    for name in overrides:
                        extra.pop(name, None)
                        extra.pop(name + "_name", None)
                    scoped_manager = DBManager({datasource: replace(config, **overrides, extra=extra)})
                    scoped = scoped_manager.get_conn(datasource, current.get("database", ""))
                    self._policy_metadata_managers[key] = (scoped_manager, scoped)
                    weakref.finalize(self, scoped_manager.close)
                connector = self._policy_metadata_managers[key][1]
        if identity is not None:
            connector = ImpersonatedMetadataConnector(connector, identity)
        bound = runtime.bind_read(connector=connector, datasource=datasource, policy_context=context)
        if bound is None:
            raise DatusException(ErrorCode.POLICY_DENIED, message="Required metric policy could not be bound for Dosi")
        actual = json.loads(bound.context_json)
        dialect = connector.dialect
        namespaces = (field.removesuffix("_name") for field in table_name_field_order(dialect)[:-1])
        coordinates = {name: current.get(name) for name in namespaces}
        if dialect == "sqlite":
            # The selected file stem and SQLite's SQL namespace (main) differ.
            coordinates.pop("database", None)
        elif dialect == "oracle":
            # The bound service is a connection target even for schema-only adapters.
            profile = self._extract_db_config(datasource) or {}
            coordinates["database"] = profile.get("service_name") or current.get("database")
        elif dialect == "hana":
            coordinates["database"] = current.get("database")  # Connection tenant.

        names = None
        for namespace, expected in coordinates.items():
            value = actual.get(namespace)
            if not expected or value == expected:
                continue
            if dialect in {"duckdb", "hive", "trino", "mysql", "tidb", "spark"} and isinstance(value, str):
                from datus.tools.sql_read_context import SqlReadContext

                if names is None:
                    names = SqlReadContext(
                        connector, datasource, capture_metadata=dialect in {"mysql", "tidb", "spark"}
                    )
                if names.canonical_name(value) == names.canonical_name(expected):
                    continue
            raise DatusException(
                ErrorCode.POLICY_DENIED,
                message=f"Dosi {namespace} does not match the policy metadata connection; switch the live connection and rebind",
            )
        return bound

    def _runtime_unavailable_message(self) -> str:
        """Return a consistent message for Dosi runtime failures."""
        if self._runtime_load_error:
            return f"Dosi runtime unavailable: {self._runtime_load_error}"
        return "Dosi runtime unavailable."

    def _require_runtime(self, tool_name: str) -> tuple[Optional[DosiRuntime], Optional[FuncToolResult]]:
        """Load the semantic runtime or return a tool failure result."""
        runtime = self.runtime
        if runtime is not None:
            return runtime, None
        return None, FuncToolResult(
            success=0,
            error=f"{tool_name} requires a successfully initialized Dosi runtime. "
            f"{self._runtime_unavailable_message()}",
        )

    def _reload_runtime(self) -> bool:
        """
        Reload the semantic runtime to pick up new configuration changes.

        This is useful after writing new metric/semantic model YAML files so
        subsequent calls discover the updated Dosi model catalog.

        Returns:
            True if reload succeeded, False otherwise
        """
        try:
            # Clear the cached runtime
            self._runtime = None
            self._runtime_context_key = None

            # Force reload by accessing the property
            if self.runtime is not None:
                logger.info("Successfully reloaded Dosi runtime")
                return True
            else:
                logger.error("Failed to reload semantic runtime")
                return False

        except Exception as e:
            logger.error(f"Error reloading semantic runtime: {e}", exc_info=True)
            return False

    @staticmethod
    def adapt_engine_result(tool: DosiTool, answer: FuncToolResult) -> FuncToolResult:
        """Record chart provenance only for successful, authorized metric reads."""
        if answer.success and tool.group == "query" and tool.reads == "warehouse" and tool.metric_scope:
            return QueryToolResult(result=answer.result, execution_context=answer.execution_context)
        return answer

    def engine_tools(self) -> DosiTools:
        """The engine's tools, granted as this object is now."""
        return DosiTools(self, self.tool_groups, metrics_only=self._metrics_only)

    def available_tools(self) -> List[Tool]:
        """The tools of the agent's groups that the project has a use for."""
        return list(self.engine_tools().available_tools())

    def selected_tools(self, selections: Iterable[str]) -> List[Tool]:
        """The tools a configuration selects, ``semantic_tools.*`` or single ones by name."""
        return list(self.engine_tools().selected_tools(selections))

    def function_tool(self, name: str) -> Optional[Tool]:
        """The tool a configuration names, or ``None`` where this agent cannot have it."""
        return self.engine_tools().function_tool(name)

    def _confirm_empty_catalog(self, runtime: DosiRuntime) -> bool:
        return confirm_no_model_files(
            runtime.config.semantic_models_path,
            runtime.config.ontology_dir or str(self.agent_config.path_manager.ontology_dir),
            path_allowed=self._path_allowed,
        )

    def _catalog_error(self, exc: Exception, runtime: DosiRuntime | None = None) -> dict[str, str] | None:
        if isinstance(exc, NoSemanticModelFilesError) and runtime is not None and self._confirm_empty_catalog(runtime):
            return {"code": "no_semantic_model_files"}
        if isinstance(exc, AmbiguousSemanticCatalogError):
            return {"code": "ambiguous_semantic_catalog"}
        return None

    def _metric_subject_paths(self, path: Optional[List[str]], *, include_hidden: bool = False) -> Dict[str, List[str]]:
        return {
            normalize_metric_name(name): parts
            for name, parts in self._metric_subject_rows(include_hidden)
            if not path or parts[: len(path)] == path
        }

    def _metric_subject_rows(self, include_hidden: bool = True) -> List[Tuple[str, List[str]]]:
        """The metrics this agent may see in the KB, each as its model names it with its subject path."""
        datasource = self._query_datasource()
        reader = self.metric_rag
        if reader.datasource_id != datasource:
            reader = MetricRAG(self.agent_config, self.sub_agent_name, datasource_id=datasource)
        verify_owner = getattr(self, "_path_allowed", None) is not None or bool(self._selected_semantic_model_path())
        # Hidden affects discovery only. Named requests still need their authorized KB paths.
        rows = reader.search_all_metrics(
            select_fields=["name", "yaml_path"] if verify_owner else ["name"], include_hidden=include_hidden
        )
        owners: dict[str, Path] = {}
        if verify_owner and rows:
            runtime = self.runtime
            if runtime is None:
                return []
            # The runtime may load a draft copy of a model. KB paths name the live project.
            for name, file in runtime.metric_artifact_paths().items():
                owner = Path(file).resolve()
                if self._artifact_live_path is not None:
                    owner = self._artifact_live_path(owner).resolve()
                owners[normalize_metric_name(name)] = owner
        found: List[Tuple[str, List[str]]] = []
        for row in rows:
            name = normalize_metric_name(row.get("name"))
            raw_path = row.get("subject_path")
            if not name or not isinstance(raw_path, list):
                continue
            if verify_owner:
                yaml_path = row.get("yaml_path")
                if not yaml_path or name not in owners:
                    continue
                artifact = Path(yaml_path)
                if not artifact.is_absolute():
                    artifact = Path(self._live_project_root or self.agent_config.project_root) / artifact
                if artifact.resolve() != owners[name]:
                    continue
            subject_path = _normalize_name_list(raw_path)
            if subject_path:
                found.append((str(row["name"]).strip(), subject_path))
        return found

    def metric_record(self, name: str, path: Optional[List[str]] = None) -> FuncToolResult:
        """One metric as a structured record, for callers that store or check it
        (metric artifacts and insight snapshots). Keep the native path even when empty.
        """
        name = str(normalize_null(name) or "").strip()
        runtime, error = self._require_runtime("get_metric")
        if error:
            return error
        try:
            metadata = self._metric_metadata([name]).get(name)
        except Exception as exc:
            logger.warning("Could not verify configured metric scope: %s", exc)
            return FuncToolResult(success=0, error="Configured metric scope could not be verified.")
        try:
            if metadata is None:
                return FuncToolResult(
                    success=0,
                    error="Requested metric is outside this agent's configured metric scope or unavailable.",
                    result={"code": "metric_outside_scope"},
                )
            detail = _run_async(runtime.describe_metric(name))
            dimensions = _run_async(runtime.get_dimensions(metric_name=name, path=path))
        except Exception as e:
            return FuncToolResult(success=0, error=f"Failed to get metric detail: {self._paths.diagnostic(str(e))}")
        record = {key: value for key, value in detail.items() if key not in ("measures", "explicit_measure")}
        record["path"] = list(metadata.get("subject_path") or [])
        rows = []
        for dimension in dimensions or []:
            row = dimension.model_dump() if hasattr(dimension, "model_dump") else dict(dimension)
            rows.append({key: value for key, value in row.items() if value is not None})
        record["dimensions"] = rows
        return FuncToolResult(success=1, result=record)

    # Internal host API used by Explorer and authoring verification.
    def query_metrics(
        self,
        metrics: Optional[List[str]] = None,
        dimensions: Optional[List[str]] = None,
        time_start: Optional[str] = None,
        time_end: Optional[str] = None,
        time_granularity: Optional[str] = None,
        where: Optional[str] = None,
        limit: Optional[int] = None,
        order_by: Optional[List[str]] = None,
        params: Optional[Dict[str, Any]] = None,
        dry_run: bool = False,
        datasource: Optional[str] = None,
    ) -> FuncToolResult:
        """Execute or compile a host-side query for preview and authoring verification."""
        if error := self._check_authoring_target("query_metrics", datasource):
            return error
        if datasource:
            try:
                return self._for_datasource(datasource).query_metrics(
                    metrics=metrics,
                    dimensions=dimensions,
                    time_start=time_start,
                    time_end=time_end,
                    time_granularity=time_granularity,
                    where=where,
                    limit=limit,
                    order_by=order_by,
                    params=params,
                    dry_run=dry_run,
                )
            except ValueError as exc:
                return FuncToolResult(success=0, error=str(exc))
        authorized_scope = None
        try:
            if (
                self._enforce_metric_scope
                or self._grouped_subjects() is not None
                or getattr(self, "_target_revision_provider", None) is not None
            ):
                authorized_scope = self.read_scope(self._bind_dosi_read())
        except Exception as exc:
            logger.warning("Could not capture configured metric scope: %s", exc)
            return FuncToolResult(success=0, error="Configured metric scope could not be verified.")
        scope_error = self._check_metric_scope(_normalize_name_list(metrics))
        if scope_error is not None:
            return scope_error
        return self._query_metrics(
            metrics=metrics,
            dimensions=dimensions,
            time_start=time_start,
            time_end=time_end,
            time_granularity=time_granularity,
            where=where,
            limit=limit,
            order_by=order_by,
            params=params,
            dry_run=dry_run,
            authorized_scope=authorized_scope,
        )

    def compile_metric_for_sql_execution(self, **arguments: Any) -> FuncToolResult:
        """Host-only handoff: compile business SQL for the enforced SQL boundary."""
        if arguments.get("dry_run") is not True:
            raise ValueError("external SQL execution requires compile-only dry_run")
        config = self._subagent_scope_config()
        if config and config.scoped_context and config.scoped_context.subjects_by_datasource is not None:
            scope_error = self._check_metric_scope(_normalize_name_list(arguments.get("metrics")))
            if scope_error is not None:
                return scope_error
        return self._query_metrics(**arguments, external_sql_execution=True)

    def _query_metrics(
        self,
        metrics: List[str],
        dimensions: Optional[List[str]] = None,
        time_start: Optional[str] = None,
        time_end: Optional[str] = None,
        time_granularity: Optional[str] = None,
        where: Optional[str] = None,
        limit: Optional[int] = None,
        order_by: Optional[List[str]] = None,
        params: Optional[Dict[str, Any]] = None,
        dry_run: bool = False,
        *,
        external_sql_execution: bool = False,
        authorized_scope: Optional[str] = None,
    ) -> FuncToolResult:
        metrics = _normalize_name_list(metrics)
        dimensions = _normalize_name_list(dimensions)
        order_by = _normalize_name_list(order_by)
        params = normalize_null(params)

        runtime, error = self._require_runtime("query_metrics")
        if error:
            return error

        if not metrics:
            return FuncToolResult(
                success=0,
                error=(
                    "query_metrics requires at least one metric name. "
                    "Pass exact names from the selected model or metric catalog."
                ),
            )
        if params is not None and not isinstance(params, dict):
            return FuncToolResult(
                success=0,
                error="query_metrics params must be an object of parameter bindings",
            )
        # Sanitize optional parameters: LLMs may pass string null placeholders
        # instead of omitting them. In particular, an empty-string limit must not
        # reach runtimes that convert a present limit with ``int(limit)``.
        time_start = normalize_null(time_start)
        time_end = normalize_null(time_end)
        time_granularity = normalize_null(time_granularity)
        if isinstance(where, str) and not where.strip():
            where = None
        limit = normalize_null(limit)
        logger.debug(
            f"query_metrics called: metrics={metrics}, dimensions={dimensions}, "
            f"time=[{time_start},{time_end}], granularity={time_granularity}, where={where}, "
            f"limit={limit}, dry_run={dry_run}"
        )

        try:
            # Execute query via runtime
            runtime_query_kwargs = {
                "metrics": metrics,
                "dimensions": dimensions,
                "time_start": time_start,
                "time_end": time_end,
                "time_granularity": time_granularity,
                "where": where,
                "limit": limit,
                "order_by": order_by or None,
                "dry_run": dry_run,
            }
            if params:
                runtime_query_kwargs["params"] = params
            execution_context = self._query_execution_context(runtime)
            compile_or_query = runtime.compile_for_sql_execution if external_sql_execution else runtime.query_metrics
            result = _run_async(compile_or_query(**runtime_query_kwargs))
            scope_error = self._query_scope_error(metrics, authorized_scope)
            if scope_error is not None:
                return scope_error
            # What cannot be written as JSON is of no use to the caller either.
            safe_metadata = {}
            for k, v in (result.metadata or {}).items():
                try:
                    json.dumps(v)
                    safe_metadata[k] = v
                except (TypeError, ValueError):
                    continue
            result_dict = {"columns": list(result.columns), "data": result.data}
            if safe_metadata:
                result_dict["metadata"] = safe_metadata

            tool_result = FuncToolResult(execution_context=execution_context, result=result_dict)
            if self.generation_evidence and dry_run:
                self.generation_evidence.record_metric_dry_run(
                    metrics,
                    tool_result,
                )
            return tool_result

        except Exception as e:
            # The metric preview shows the parts of a rejection beside its message.
            payload = getattr(e, "payload", None)
            if payload is not None and getattr(payload, "error_type", None) == "semantic_validation_error":
                data = self._paths.diagnostics(
                    payload.model_dump() if hasattr(payload, "model_dump") else dict(payload)
                )
                for key in ("condition", "parts"):
                    if not data.get(key):
                        data.pop(key, None)
                logger.debug(f"query_metrics validation rejection: code={data.get('code')}")
                message = data.get("message") or "query_metrics validation failed"
                return FuncToolResult(success=0, error=message, result=data)
            logger.error(f"Error querying metrics: {e}")
            return FuncToolResult(
                success=0,
                error=f"Failed to query metrics: {self._paths.diagnostic(str(e))}",
                result={"execution_info": e.execution_info}
                if getattr(e, "execution_info", None)
                else self._catalog_error(e, runtime),
            )

    def _query_scope_error(self, metrics: List[str], authorized_scope: Optional[str]) -> Optional[FuncToolResult]:
        if authorized_scope is not None and self.read_scope(self._bind_dosi_read()) != authorized_scope:
            scope = (
                "Semantic model target or metric scope"
                if getattr(self, "_target_revision_provider", None) is not None
                else "Configured metric scope"
            )
            return FuncToolResult(
                success=0,
                error=f"{scope} changed while the query was running; retry in the current scope.",
            )
        return self._check_metric_scope(metrics)

    def validate_semantic(
        self,
        scope: Literal["all", "semantic_model"] = "all",
        semantic_model_name: str = "",
        semantic_model_file: str = "",
    ) -> FuncToolResult:
        """
        Check model structure, references and metric compilation (requires runtime).

        This does not execute business queries or compare values against a baseline.
        After successful validation, the runtime is reloaded to pick up any new
        metrics or semantic model changes. This ensures that subsequent calls to
        query_metrics can find newly created metrics.

        Args:
            scope: Validation scope. Use "all" for full semantic-layer validation,
                including metrics. Use "semantic_model" when generating semantic
                models before metric definitions exist; this still fails on real
                semantic model errors but ignores the expected no-metrics issue.
            semantic_model_name: Optional OSI model to validate. Required with
                scope="semantic_model" when a datasource contains multiple models.
            semantic_model_file: Exact existing YAML path in a semantic authoring session.
                Omit to use the active target when authoring.

        Returns:
            FuncToolResult with validation status and issues
        """
        if error := self._check_authoring_target("validate_semantic", semantic_model_file=semantic_model_file):
            return error
        scope = normalize_null(scope) or "all"
        semantic_model_name = str(normalize_null(semantic_model_name) or "").strip()
        if scope not in ("all", "semantic_model"):
            return FuncToolResult(
                success=0,
                error="scope must be one of: all, semantic_model",
                result=None,
            )

        logger.debug(f"validate_semantic called scope={scope} semantic_model_name={semantic_model_name}")
        runtime, error = self._require_runtime("validate_semantic")
        if error:
            error.result = None
            return error

        try:
            validation_metric_names: Optional[List[str]] = None
            if callable(self._semantic_metric_names_provider):
                validation_metric_names = _normalize_name_list(self._semantic_metric_names_provider())
            validation_kwargs: Dict[str, Any] = {"scope": scope}
            if semantic_model_name:
                validation_kwargs["semantic_model_name"] = semantic_model_name
            if validation_metric_names is not None:
                validation_kwargs["metric_names"] = validation_metric_names
            validation_result = _run_async(runtime.validate_semantic(**validation_kwargs))
            validation_metadata = getattr(validation_result, "metadata", None)

            # Serialize ValidationIssue objects to dicts
            issues_data = [
                self._paths.diagnostics(_serialize_validation_issue(issue)) for issue in validation_result.issues
            ]

            ignored_issues = []
            effective_issues = issues_data
            if scope == "semantic_model":
                ignored_issues = [issue for issue in issues_data if _is_no_metrics_present_issue(issue)]
                effective_issues = [issue for issue in issues_data if not _is_no_metrics_present_issue(issue)]

            effective_valid = validation_result.valid or (
                _validation_has_errors(ignored_issues) and not _validation_has_errors(effective_issues)
            )

            if issues_data:
                logger.warning(
                    "Semantic validation issues scope=%s valid=%s effective_valid=%s issues=%d ignored=%d",
                    scope,
                    validation_result.valid,
                    effective_valid,
                    len(effective_issues),
                    len(ignored_issues),
                )
                logger.debug(
                    "Full semantic validation issues=%s ignored=%s",
                    json.dumps(effective_issues, ensure_ascii=False),
                    json.dumps(ignored_issues, ensure_ascii=False),
                )

            # If validation succeeded, reload the runtime to pick up new metrics
            if effective_valid:
                logger.debug("Validation succeeded, reloading runtime to pick up new metrics...")
                self._reload_runtime()

            compact_issues = [
                issue.model_dump(exclude_none=True) for issue in _compact_validation_issues(effective_issues)
            ]
            compact_ignored_issues = [
                issue.model_dump(exclude_none=True) for issue in _compact_validation_issues(ignored_issues)
            ]
            result_payload = {
                "valid": effective_valid,
                "issues": compact_issues,
                "scope": scope,
                "ignored_issues": compact_ignored_issues,
                "issue_count": len(effective_issues),
                "ignored_issue_count": len(ignored_issues),
            }
            if effective_valid and isinstance(validation_metadata, dict):
                metric_digests = validation_metadata.get("compiled_metric_digests")
                if isinstance(metric_digests, dict):
                    result_payload["compiled_metric_digests"] = dict(metric_digests)
                    result_payload["compiled_metric_count"] = len(metric_digests)
            if effective_valid and semantic_model_name:
                result_payload.update(self._semantic_model_artifact_evidence(semantic_model_name))

            tool_result = FuncToolResult(
                success=1 if effective_valid else 0,
                result=result_payload,
                error=None if effective_valid else _format_validation_error(effective_issues),
            )
            if self.generation_evidence:
                self.generation_evidence.record_validation_result(tool_result)
                if effective_valid:
                    self.generation_evidence.record_compiled_validation(
                        validation_metadata,
                        metric_names=validation_metric_names,
                    )
            # Evidence above reads and hashes the actual artifact. Only the public
            # result uses a path the caller can submit again through the live scope.
            if path := result_payload.get("semantic_model_file"):
                public = {**result_payload, "semantic_model_file": self._paths.public_path(path)}
                return tool_result.model_copy(update={"result": public})
            return tool_result

        except Exception as e:
            logger.error(f"Error validating semantic config: {e}", exc_info=True)
            return FuncToolResult(
                success=0,
                error=f"Failed to validate semantic config: {self._paths.diagnostic(str(e))}",
                result=None,
            )

    # Dosi parameter names come from metric declarations and require an open schema.

    # Dosi parameter names come from metric declarations and require an open schema.
