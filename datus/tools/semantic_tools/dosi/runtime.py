# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""The Agent-owned Dosi runtime: translates existing tool calls to the native engine.

All planning, SQL generation, and execution happen inside the Rust engine;
this class maps the Datus contract onto the engine API. Engine calls are
synchronous and GIL-releasing, so they run under ``asyncio.to_thread``.

Each native engine instance still serves one OSI model file. Directory-backed
runtimes maintain one engine handle per file and route globally unique metric
names to their owning model. Subject-tree ``path`` filters apply to discovery;
metric identity remains name-based.
"""

from __future__ import annotations

import asyncio
import hashlib
import threading
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import sqlglot
import yaml
from sqlglot import exp
from sqlglot.errors import SqlglotError

from datus.storage.semantic_model.artifact_file import semantic_bundle_read_lock
from datus.tools.semantic_tools.authoring import MetricMutationResult, MetricSource
from datus.tools.semantic_tools.dosi.authoring import dosi_validation_text_payload
from datus.tools.semantic_tools.dosi.config import DosiConfig
from datus.tools.semantic_tools.dosi.dialects import resolve_engine_dialect, resolve_profile_dialect
from datus.tools.semantic_tools.dosi.engine import (
    CatalogSignature,
    EngineHandle,
    EngineRegistry,
    PathAllowed,
    binding_supports_ontology,
    call_dosi,
    datus_extension_version,
    load_binding,
    resolve_dosi_impersonation,
    resolve_model_files,
)
from datus.tools.semantic_tools.dosi.errors import (
    SemanticValidationException,
    raise_mapped,
    validation_error_from_query_error,
)
from datus.tools.semantic_tools.dosi.model import (
    document_model_names,
    iter_semantic_models,
    load_document,
    metric_payloads,
    queryable_grains,
    validation_diagnostics,
)
from datus.tools.semantic_tools.exceptions import (
    AmbiguousSemanticCatalogError,
    NoSemanticModelFilesError,
    SemanticCoreException,
)
from datus.tools.semantic_tools.models import (
    DimensionInfo,
    MetricDefinition,
    QueryResult,
    SemanticModelInfo,
    SemanticValidationError,
    ValidationIssue,
    ValidationResult,
)
from datus.tools.semantic_tools.osi_document import normalize_display_name
from datus.utils.loggings import get_logger

logger = get_logger(__name__)


def _all_metrics(engine: Any) -> List[Dict[str, Any]]:
    """Internal routing and projection need even non-discoverable metrics."""
    try:
        return engine.metrics(include_hidden=True)
    except TypeError:  # Older bindings accept no keyword arguments.
        return engine.metrics()


def _metric_definitions(engine: Any, metrics: list[str]) -> dict[str, dict[str, Any]]:
    """Read bounded history evidence from the executing engine, even if its handle has since reloaded."""
    definitions = {}
    for name in metrics[:8]:
        try:
            detail = engine.metric(name)
            definition = {
                key: detail[key][:1024] for key in ("description", "expr") if isinstance(detail.get(key), str)
            }
            datasets = detail.get("datasets")
            if isinstance(datasets, list):
                definition["datasets"] = [item[:160] for item in datasets[:16] if isinstance(item, str)]
            if definition:
                definitions[name] = definition
        except Exception:
            logger.debug("Metric definition unavailable for query history", exc_info=True)
    return definitions


def _uses_window(metrics: list[str], catalog: dict[str, dict[str, Any]]) -> bool:
    """A derived metric can read a window without declaring a window of its own."""
    pending = list(metrics)
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen or name not in catalog:
            continue
        seen.add(name)
        row = catalog[name]
        if row.get("window_family"):
            return True
        if row.get("derive_base"):
            pending.append(row["derive_base"])
        pending.extend(member["metric"] for member in row.get("derive_members") or [])
    return False


def native_filters(
    where: str | None,
    context_filter: str | None,
    *,
    metric_names: set[str],
    result_dimensions: list[str],
) -> dict[str, str]:
    """Translate Agent predicates to Dosi's input (where_sql) and result (having) stages."""
    inputs = [context_filter] if context_filter else []
    outputs = []
    if where:
        # Split only AND at the top level. An OR involving a metric must be
        # evaluated as a whole, and names inside SQL literals are not columns.
        try:
            predicate = sqlglot.parse_one(where).unnest()
        except SqlglotError:
            # Leave malformed input intact for Dosi's structured diagnostics.
            inputs.append(where)
        else:
            groups = {name.casefold() for name in result_dimensions}
            groups.update(name.rsplit(".", 1)[-1].casefold() for name in result_dimensions)
            terms = list(predicate.flatten(unnest=False)) if isinstance(predicate, exp.And) else [predicate]
            result_terms = []
            for term in terms:
                columns = {".".join(part.name for part in col.parts).casefold() for col in term.find_all(exp.Column)}
                result = columns & metric_names or (columns and columns <= groups)
                result_terms.append(bool(result))
            if all(result_terms):
                outputs.append(where)
            elif not any(result_terms):
                inputs.append(where)
            else:
                for term, result in zip(terms, result_terms):
                    (outputs if result else inputs).append(term.sql())
    return {
        key: parts[0] if len(parts) == 1 else " AND ".join(f"({part})" for part in parts)
        for key, parts in (("where_sql", inputs), ("having", outputs))
        if parts
    }


def _echo(compiled: Dict[str, Any]) -> Dict[str, Any]:
    """The engine's ``warnings`` — a condition some part of the query could
    not read, a source the period does not scope — passed through so the
    caller sees every condition that did not land."""
    warnings = compiled.get("warnings")
    return {"warnings": warnings} if warnings else {}


def _lod_definition(row: Dict[str, Any]) -> Optional[str]:
    """A fixed field's declaration as Dosi spells it — ``fixed(base, dims…)`` —
    rebuilt from the dimension row's ``lod_*`` keys; None for an ordinary field."""
    mode, base = row.get("lod_mode"), row.get("lod_base")
    if not mode or not base:
        return None
    return f"{mode}({', '.join([str(base), *(str(d) for d in row.get('lod_dims') or [])])})"


class DosiRuntime:
    """Agent's model catalog, query, validation, and editor boundary for Dosi."""

    def __init__(
        self,
        config: DosiConfig,
        *,
        read_policy_provider: Optional[Callable[[], Any]] = None,
        path_allowed: PathAllowed | None = None,
    ):
        self._read_policy_provider = read_policy_provider
        self.service_type = "dosi"
        self.datasource = config.datasource
        self.config: DosiConfig = config
        self._registry = EngineRegistry(config, path_allowed=path_allowed)
        self._catalog_lock = threading.Lock()
        self._catalog_signature: CatalogSignature = ()
        self._catalog_handles: tuple[tuple[str, EngineHandle], ...] = ()
        self._metric_to_path: Dict[str, str] = {}
        self._model_to_path: Dict[str, str] = {}

    def _policy_kwargs(self) -> dict:
        provider = getattr(self, "_read_policy_provider", None)
        policy = provider() if provider is not None else None
        return {"policy": policy, "policy_required": True} if policy is not None else {}

    @staticmethod
    def _policy_scope(kwargs: dict) -> str:
        policy = kwargs.get("policy")
        if policy is None:
            return "unprotected"
        return hashlib.sha256((policy.snapshot_json + policy.context_json).encode()).hexdigest()

    def initialize(self) -> dict[str, str]:
        """Load existing files independently; absent/broken models keep authoring usable."""
        self.model_errors: dict[str, str] = {}
        try:
            _, handles = self._registry.snapshot()
        except SemanticCoreException as exc:
            self.model_errors["<catalog>"] = str(exc)
            return self.model_errors
        for path, handle in handles:
            try:
                handle.get()
            except SemanticCoreException as exc:
                self.model_errors[path] = str(exc)
        return dict(self.model_errors)

    def load_model(self, path: str, *, allow_invalid: bool = False):
        from datus.tools.semantic_tools.dosi.files import file_engine

        return file_engine(path, config=self.config, allow_invalid=allow_invalid)

    # ==================== Semantic Model Interface ====================

    @classmethod
    def from_agent_config(
        cls, agent_config: Any, *, semantic_model_path: Optional[str] = None, ontology_enabled: bool = False
    ) -> "DosiRuntime":
        """Build the semantic runtime without constructing navigation or RAG tools."""
        from datus.configuration.agent_config import (
            _apply_runtime_db_context_to_dosi_profile,
            _db_config_to_dosi_profile,
        )
        from datus.tools.semantic_tools.dosi.engine import has_model_files

        context = agent_config.runtime_db_context()
        datasource = context.get("datasource") or agent_config.current_datasource
        profile = _apply_runtime_db_context_to_dosi_profile(
            _db_config_to_dosi_profile(agent_config.current_db_config(datasource), datasource=datasource), context
        )
        config = DosiConfig(
            datasource=datasource,
            db_config=profile,
            timeout_seconds=float((profile or {}).get("timeout_seconds", 30)),
            semantic_models_path=str(agent_config.path_manager.semantic_model_path(datasource)),
            semantic_model_path=semantic_model_path or None,
        )
        if ontology_enabled or not has_model_files(config):
            config = config.model_copy(update={"ontology_dir": str(agent_config.path_manager.ontology_dir)})
        return cls(config)

    def list_semantic_models(
        self,
        catalog_name: str = "",
        database_name: str = "",
        schema_name: str = "",
    ) -> List[SemanticModelInfo]:
        handles, _, _ = self._catalog()
        return [self._model_info(row) for _, handle in handles for row in handle.get().datasets()]

    def get_semantic_model(
        self,
        table_name: str,
        catalog_name: str = "",
        database_name: str = "",
        schema_name: str = "",
    ) -> Optional[SemanticModelInfo]:
        handles, _, _ = self._catalog()
        for _, handle in handles:
            for row in handle.get().datasets():
                source = str(row.get("source", ""))
                if table_name in (row.get("name"), source) or source.endswith(f".{table_name}"):
                    return self._model_info(row)
        return None

    # ==================== Metrics Interface ====================

    def metric_artifact_paths(self) -> dict[str, str]:
        """Return the catalog's actual artifact owner for each executable metric."""
        _, metric_to_path, _ = self._catalog()
        return metric_to_path

    def _metric_snapshot(self, model_path: str, handle: EngineHandle, include_hidden: bool):
        with semantic_bundle_read_lock(model_path, self.config.ontology_dir):
            engine = handle.get()
            rows = _all_metrics(engine) if include_hidden else engine.metrics()
            return rows, engine.datasets(), engine.dimensions(), self._metric_payloads(model_path)

    async def list_metrics(
        self,
        path: Optional[List[str]] = None,
        limit: int = 100,
        offset: int = 0,
        include_hidden: bool = False,
    ) -> List[MetricDefinition]:
        return await asyncio.to_thread(
            self.list_metrics_sync, path=path, limit=limit, offset=offset, include_hidden=include_hidden
        )

    def list_metrics_sync(
        self,
        path: Optional[List[str]] = None,
        limit: int = 100,
        offset: int = 0,
        include_hidden: bool = False,
    ) -> List[MetricDefinition]:
        """List metrics on the calling thread, preserving artifact-lock ownership.

        Synchronous publishers already hold the model's reentrant thread lock.
        Sending any part of this read to another thread would deadlock against
        that publisher. Async callers use ``list_metrics`` to offload the whole
        operation without blocking their event loop.
        """
        extension_version = datus_extension_version()
        handles, _, _ = self._catalog()
        metrics = []
        for model_path, handle in handles:
            rows, dataset_rows, dimension_rows, payloads = self._metric_snapshot(model_path, handle, include_hidden)
            for row in rows:
                hints = payloads.get(str(row.get("name") or ""), {})
                metric_path = (
                    [str(item) for item in hints.get("subject_path")]
                    if isinstance(hints.get("subject_path"), list)
                    else None
                )
                if path and (metric_path is None or metric_path[: len(path)] != path):
                    continue
                window = hints.get("window")
                effective_time = self._effective_time_dimension(row, dataset_rows, dimension_rows)
                metadata: Dict[str, Any] = {
                    "datasets": list(row.get("datasets") or []),
                    "base_kind": row.get("kind"),
                    "required_dimensions": list(row.get("required_dimensions") or []),
                    "datus_ext_version": extension_version,
                }
                for key in ("params", "param_schema"):
                    value = row.get(key)
                    if value:
                        metadata[key] = value
                # The D-DERIVE columns stop at the selection-sized scalars:
                # they let a caller tell a derived metric from its base, and
                # `derive_expr` — the authored formula — says how it is
                # assembled, which is what makes a composite decomposable.
                # `derive_members` cannot answer that: it folds coefficients
                # across inlined levels and keeps none for a non-linear
                # member, so a ratio reads as two bare metric names with
                # nothing saying they are divided. The structural columns
                # (derive_members, leaf_measures, conformed_dimensions,
                # attribution) stay off this listing; get_dimensions consumes
                # conformed_dimensions natively.
                for key in ("window_family", "window_function"):
                    if row.get(key):
                        metadata[key] = row[key]
                for key in (
                    "derive_family",
                    "derive_base",
                    "derive_expr",
                    "subset_of",
                ):
                    value = row.get(key)
                    if value is not None:
                        metadata[key] = value
                if effective_time:
                    metadata["time_dimension"] = effective_time
                if isinstance(window, dict):
                    # Whether a query needs a grouped time axis is a compile
                    # probe; get_dimensions makes it for the one metric asked
                    # about (and marks the axis time_axis_required), so the
                    # catalog listing compiles nothing.
                    metadata["window"] = window
                if "fill_nulls_with" in hints:
                    metadata["fill_nulls_with"] = hints["fill_nulls_with"]
                metrics.append(
                    MetricDefinition(
                        name=row["name"],
                        display_name=normalize_display_name(row.get("display_name")) or None,
                        description=row.get("description") or None,
                        type=("window" if isinstance(window, dict) else row.get("kind")),
                        # Metric-level dimension discovery belongs to
                        # get_dimensions(), which delegates candidate selection and
                        # recommendation to Dosi's metric-scoped catalog.
                        dimensions=[],
                        measures=list(row.get("measures") or []),
                        unit=(str(hints.get("unit")) if hints.get("unit") is not None else None),
                        format=(str(hints.get("format")) if hints.get("format") is not None else None),
                        path=metric_path,
                        metadata=metadata,
                    )
                )
        return metrics[offset : offset + limit]

    async def describe_metric(self, metric_name: str) -> Dict[str, Any]:
        """One metric in full, as Dosi describes it (``Engine.metric``): its
        ``expr``, the datasets it can be grouped by, every parameter a query can
        bind for it, its time grains and whether it needs a grouped time axis."""
        handle = await asyncio.to_thread(self._handle_for_metric, metric_name)
        engine = await asyncio.to_thread(handle.get)
        binding = await asyncio.to_thread(load_binding)
        try:
            return await asyncio.to_thread(engine.metric, metric_name)
        except Exception as exc:  # noqa: BLE001 - mapped to typed errors below
            raise_mapped(exc, binding, requested_metrics=[metric_name], requested_dimensions=[])
            raise  # unreachable; raise_mapped always raises

    async def describe_dataset(self, dataset_name: str) -> Dict[str, Any]:
        """One dataset in full, as Dosi describes it (``Engine.dataset``): its
        fields with their expressions and fixed-field declarations, keys, time
        axis and relationships. The dataset is looked up across every model file
        of the datasource."""
        handles, _, _ = await asyncio.to_thread(self._catalog)
        known: List[str] = []
        for _, handle in handles:
            engine = await asyncio.to_thread(handle.get)
            names = [str(row.get("name") or "") for row in await asyncio.to_thread(engine.datasets)]
            if dataset_name in names:
                binding = await asyncio.to_thread(load_binding)
                try:
                    return await asyncio.to_thread(engine.dataset, dataset_name)
                except Exception as exc:  # noqa: BLE001 - mapped to typed errors below
                    raise_mapped(exc, binding, requested_metrics=[], requested_dimensions=[])
                    raise  # unreachable; raise_mapped always raises
            known.extend(name for name in names if name)
        raise SemanticValidationException(
            SemanticValidationError(
                code="unknown_dataset",
                message=(f"unknown dataset {dataset_name!r} | candidates: {', '.join(sorted(known)) or '(none)'}"),
            )
        )

    async def get_dimensions(
        self,
        metric_name: str,
        path: Optional[List[str]] = None,
    ) -> List[DimensionInfo]:
        handle = await asyncio.to_thread(self._handle_for_metric, metric_name)
        engine = await asyncio.to_thread(handle.get)
        binding = await asyncio.to_thread(load_binding)
        # Dosi owns the metric-scoped candidate set, D-DIM recommendation,
        # conformance filtering, and ordering. Keep those semantics in one
        # place; this runtime only enriches native time rows with the grains that
        # compile for this metric and target.
        try:
            rows = await asyncio.to_thread(engine.dimensions, metric_name)
        except Exception as exc:  # noqa: BLE001 - mapped to typed errors below
            raise_mapped(
                exc,
                binding,
                requested_metrics=[metric_name],
                requested_dimensions=[],
            )
            raise  # unreachable; raise_mapped always raises
        metric_rows = await asyncio.to_thread(_all_metrics, engine)
        dataset_rows = await asyncio.to_thread(engine.datasets)
        metric_row = next(row for row in metric_rows if row.get("name") == metric_name)
        required_dimensions = list(metric_row.get("required_dimensions") or [])
        identity = resolve_dosi_impersonation(self.config)
        connection = handle.profile_name
        dialect = self._dry_run_dialect(binding, connection)

        # Dosi states whether a query must group by the time axis, from the
        # metric's definition over every level it is computed through.
        description = await asyncio.to_thread(engine.metric, metric_name)
        requires_time_axis = bool(description.get("requires_time_axis"))
        physical_time_dimension = self._effective_time_dimension(
            metric_row,
            dataset_rows,
            [row for row in rows if row.get("name") != "metric_time"],
        )
        has_metric_time = any(row.get("name") == "metric_time" for row in rows)

        def _time_grains() -> Dict[str, List[str]]:
            supported: Dict[str, List[str]] = {}
            metric_time_error: Any = None
            for row in rows:
                name = str(row.get("name") or "")
                if not name or not row.get("is_time"):
                    continue
                grains: List[str] = []
                for grain in queryable_grains(row.get("time_granularity")):
                    group_by = [{"field": name, "grain": grain}]
                    group_by.extend({"field": dim} for dim in required_dimensions if dim != name)
                    if requires_time_axis and name not in {
                        "metric_time",
                        physical_time_dimension,
                    }:
                        group_by.append({"field": "metric_time", "grain": grain})
                    error = self._probe_compile(
                        engine,
                        binding,
                        metric_name,
                        group_by,
                        dialect=dialect,
                        connection=connection,
                        identity=identity,
                    )
                    if error is None:
                        grains.append(grain)
                    elif name == "metric_time" and metric_time_error is None:
                        metric_time_error = error
                supported[name] = grains

            has_supported_axis = bool(
                supported.get("metric_time") or (not has_metric_time and supported.get(physical_time_dimension))
            )
            if requires_time_axis and not has_supported_axis:
                if metric_time_error is not None:
                    raise_mapped(
                        metric_time_error,
                        binding,
                        requested_metrics=[metric_name],
                        requested_dimensions=["metric_time"],
                    )
                raise SemanticValidationException(
                    SemanticValidationError(
                        code="no_primary_time_dimension",
                        metrics=[metric_name],
                        required_dimensions=["metric_time"],
                        message=(
                            f"metric {metric_name!r} requires a time axis, but "
                            "no supported metric_time grain was available"
                        ),
                    )
                )
            return supported

        grains_by_name = await asyncio.to_thread(_time_grains)
        primary_time = "metric_time" if has_metric_time else physical_time_dimension
        required_time = primary_time if requires_time_axis else None
        return [
            DimensionInfo(
                name=str(row.get("name") or ""),
                description=row.get("description") or None,
                required=row.get("name") in required_dimensions or row.get("name") == required_time,
                required_reason=(
                    "time_axis"
                    if row.get("name") == required_time
                    else "metric_definition"
                    if row.get("name") in required_dimensions
                    else None
                ),
                time_axis_required=row.get("name") == required_time,
                type="time" if row.get("is_time") else None,
                is_primary_time=row.get("name") == primary_time,
                time_granularities=(grains_by_name.get(str(row.get("name") or ""), []) if row.get("is_time") else []),
                recommended=row.get("is_dimension"),
                recommendation_source=(str(row.get("source")) if row.get("source") is not None else None),
                definition=_lod_definition(row),
                params=row.get("params") or None,
            )
            for row in rows
            if row.get("name")
        ]

    async def lineage_graph(
        self,
        *,
        model: Optional[str] = None,
        redact_sql: bool = False,
    ) -> List[Dict[str, Any]]:
        """Metric lineage DAGs (dosi graph contract v2), one per model file.

        A pure projection of the compiled model — four lanes (physical table
        → dataset → atomic metric → derived metric), seven edge kinds; no SQL
        executes. ``model`` narrows the result to the file declaring that
        semantic model; ``redact_sql`` replaces every SQL text and opaque
        custom-extension ``data`` value in the payload with ``"<redacted>"``
        while keeping the graph shape intact.
        """
        handles, _, model_to_path = await asyncio.to_thread(self._catalog)
        if model is not None:
            path = model_to_path.get(model)
            if path is None:
                known = ", ".join(sorted(model_to_path)) or "<none>"
                raise SemanticCoreException(f"semantic model {model!r} not found (known models: {known})")
            handles = tuple((p, h) for p, h in handles if p == path)
        graphs: List[Dict[str, Any]] = []
        for _, handle in handles:
            engine = await asyncio.to_thread(handle.get)
            lineage = getattr(engine, "lineage", None)
            if lineage is None:
                raise SemanticCoreException(
                    "the installed dosi-engine binding predates the lineage API; upgrade to dosi-engine>=0.1.9"
                )
            graphs.append(await asyncio.to_thread(lineage, redact_sql=redact_sql))
        return graphs

    def artifact_metric_binding(self, metric_name: str) -> dict[str, Any]:
        """Resolve an artifact's metric to its complete model and connection.

        Model names remain unique within a datasource. The full document hash
        pins datasets, relationships and derived members as well as the metric.
        """
        handles, metric_to_path, _ = self._catalog()
        path = metric_to_path.get(metric_name)
        if path is None:
            self._raise_for_unavailable_metrics([metric_name])
            candidates = ", ".join(sorted(metric_to_path))
            raise SemanticValidationException(
                SemanticValidationError(
                    code="unknown_metric",
                    metrics=[metric_name],
                    message=(f"unknown metric {metric_name!r} | candidates: {candidates or '(none)'}"),
                )
            )
        handle = dict(handles)[path]
        metric = next((row for row in _all_metrics(handle.get()) if row.get("name") == metric_name), None)
        if metric is None:
            raise SemanticCoreException("Metric is absent from the compiled model")
        return {
            "datasets": list(metric.get("datasets") or []),
            "model_path": path,
            "model_revision": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "datasource": self.datasource or handle.profile_name or "default",
        }

    async def compile_for_sql_execution(self, **arguments: Any) -> QueryResult:
        """Compile for a host that applies policies at its final SQL boundary.

        Artifact execution uses DBFuncTool to protect the complete SQL once.
        This request-local compiler cannot execute rows or change the provider
        on this runtime or its shared engine handles.
        """
        if arguments.get("dry_run") is not True:
            raise ValueError("external SQL execution requires compile-only dry_run")
        return await DosiRuntime(self.config).query_metrics(**arguments)

    async def query_metrics(
        self,
        metrics: List[str],
        dimensions: Optional[List[str]] = None,
        time_start: Optional[str] = None,
        time_end: Optional[str] = None,
        time_granularity: Optional[str] = None,
        where: Optional[str] = None,
        limit: Optional[int] = None,
        order_by: Optional[List[str]] = None,
        dry_run: bool = False,
        *,
        params: Optional[Dict[str, Any]] = None,
        context_filter: Optional[str] = None,
    ) -> QueryResult:
        identity = resolve_dosi_impersonation(self.config)
        policy_kwargs = await asyncio.to_thread(self._policy_kwargs)
        binding = await asyncio.to_thread(load_binding)
        handle = await asyncio.to_thread(self._handle_for_metrics, metrics)
        engine = await asyncio.to_thread(handle.get)
        dimensions = list(dimensions or [])
        # Fetch native metadata off the event loop.
        dimension_rows = await asyncio.to_thread(engine.dimensions)
        metric_rows = await asyncio.to_thread(_all_metrics, engine)
        dataset_names: List[str] = []
        if handle.has_ontology:
            dataset_names = await asyncio.to_thread(lambda: [str(row.get("name")) for row in engine.datasets()])
            concept_time = await asyncio.to_thread(self._concept_time_dimensions, engine, dimensions)
            dimension_rows = [*dimension_rows, *({"name": name, "is_time": True} for name in sorted(concept_time))]

        query = await asyncio.to_thread(
            self._build_query,
            dimension_rows,
            metric_rows,
            metrics=metrics,
            dimensions=dimensions,
            time_start=time_start,
            time_end=time_end,
            time_granularity=time_granularity,
            where=where,
            limit=limit,
            order_by=order_by,
            params=params,
            context_filter=context_filter,
            metric_dimensions=engine.dimensions,
        )
        time_fields = self._query_time_dimensions(dimension_rows, dimensions)
        # Reuse the engine's field roles and the exact grains sent in this query.
        # A missing grain means raw time keys; do not infer a coarser bucket.
        time_dimensions = {
            item["field"]: item.get("grain") for item in query["group_by"] if item["field"] in time_fields
        }
        connection = handle.profile_name
        if handle.has_ontology:
            query = await asyncio.to_thread(
                self._order_by_requested_columns,
                query,
                dimensions,
                partial(call_dosi, engine.compile, identity=identity),
                self._dry_run_dialect(binding, connection),
                connection,
                policy_kwargs,
            )
        try:
            if dry_run:
                compiled = await asyncio.to_thread(
                    call_dosi,
                    engine.compile,
                    query,
                    identity=identity,
                    dialect=self._dry_run_dialect(binding, connection),
                    connection=connection,
                    # Dry-run SQL is read by humans and LLM callers, never fed
                    # to a driver, so hand back the formatted form.
                    pretty=True,
                    **policy_kwargs,
                )
                self._log_query_sql(compiled, event="sql.dosi.compile", operation="metrics", connection=connection)
                return QueryResult(
                    columns=["sql"],
                    data=[{"sql": compiled["sql"]}],
                    metadata={
                        "sql": compiled["sql"],
                        "dialect": compiled["dialect"],
                        "dry_run": True,
                        "explain": True,
                        "time_dimensions": time_dimensions,
                        **({"outputs": compiled["outputs"]} if compiled.get("outputs") is not None else {}),
                        **_echo(compiled),
                    },
                )
            result = await self._execute_query(binding, engine, query, connection, policy_kwargs, identity=identity)
            columns, rows = list(result["columns"]), list(result["rows"])
            if handle.has_ontology:
                columns, rows = self._label_requested_columns(result, dataset_names)
            return QueryResult(
                columns=columns,
                data=rows,
                metadata={
                    "_policy_scope": self._policy_scope(policy_kwargs),
                    "_metric_definitions": await asyncio.to_thread(_metric_definitions, engine, metrics),
                    "sql": result["sql"],
                    "dialect": result["dialect"],
                    "row_count": result["row_count"],
                    **({"execution_info": result["execution_info"]} if result.get("execution_info") else {}),
                    "time_dimensions": time_dimensions,
                    **({"outputs": result["outputs"]} if result.get("outputs") is not None else {}),
                    **(
                        {"requested_columns": result["requested_columns"]}
                        if result.get("requested_columns") is not None
                        else {}
                    ),
                    **_echo(result),
                },
            )
        except Exception as exc:  # noqa: BLE001 - mapped to typed errors below
            raise_mapped(
                exc,
                binding,
                requested_metrics=metrics,
                requested_dimensions=dimensions,
                requested_time_granularity=time_granularity,
                metric_date_range=bool(time_start or time_end),
            )
            raise  # unreachable; raise_mapped always raises

    # ==================== Ontology Interface ====================

    def ontology_handles(self) -> List[tuple[str, EngineHandle]]:
        """Model files that load with a paired ontology, in catalog order."""
        handles, _, _ = self._catalog()
        return [(path, handle) for path, handle in handles if handle.has_ontology]

    def has_ontology(self) -> bool:
        """Whether any engine of this datasource loads an ontology."""
        return bool(self.ontology_handles())

    def unpaired_ontologies(self) -> List[str]:
        """Files in the ontology directory that bind no model of this datasource and no mapping uses."""
        self._catalog()
        return self._registry.unpaired_ontologies()

    def ontology_info(self) -> List[Dict[str, Any]]:
        """``Engine.ontology_info()`` per ontology-backed model file."""
        infos: List[Dict[str, Any]] = []
        for model_path, handle in self.ontology_handles():
            engine = handle.get()
            info_fn = getattr(engine, "ontology_info", None)
            info = info_fn() if callable(info_fn) else None
            infos.append(
                {
                    **(dict(info) if isinstance(info, dict) else {"source_path": handle.ontology_source}),
                    "model_file": model_path,
                }
            )
        return infos

    def _require_ontology_handles(self) -> List[tuple[str, EngineHandle]]:
        binding = load_binding()
        if not binding_supports_ontology(binding):
            raise SemanticCoreException(
                "the installed dosi-engine binding cannot describe ontologies; "
                "upgrade dosi-engine to a build whose Engine has describe() and paths()"
            )
        handles = self.ontology_handles()
        if not handles:
            raise SemanticCoreException(f"no ontology is loaded for datasource {self.datasource!r}")
        return handles

    def _first_answer(self, call: Any, **request_context: Any) -> Any:
        """Ask each ontology-backed engine in turn; the first that knows the concept answers.

        Concept names are only unique within one ontology, and a datasource
        normally has one, so asking in catalog order is the routing rule. When
        no engine knows the name, the last engine's rejection is raised: it
        carries the candidates the agent retries with.
        """
        binding = load_binding()
        last_exc: Optional[BaseException] = None
        for _, handle in self._require_ontology_handles():
            engine = handle.get()
            try:
                return call(engine), handle
            except binding.QueryError as exc:
                last_exc = exc
        assert last_exc is not None
        raise_mapped(last_exc, binding, **request_context)
        raise last_exc  # unreachable; raise_mapped always raises

    async def describe(self, name: Optional[str] = None) -> Dict[str, Any]:
        """The ontology's concept catalog, or one concept's detail.

        Payloads are the engine's own (the same JSON as the Dosi MCP
        ``describe`` tool). A datasource with several ontology-backed model
        files returns ``{"ontologies": [catalog, ...]}`` for the catalog.
        """
        name = str(name or "").strip() or None
        if name is None:
            handles = await asyncio.to_thread(self._require_ontology_handles)
            catalogs = []
            for model_path, handle in handles:
                engine = await asyncio.to_thread(handle.get)
                catalog = await asyncio.to_thread(engine.describe)
                catalogs.append({**catalog, "model_file": Path(model_path).name})
            return catalogs[0] if len(catalogs) == 1 else {"ontologies": catalogs}
        detail, _ = await asyncio.to_thread(self._first_answer, lambda engine: engine.describe(name))
        return detail

    async def concept_paths(self, source: str, target: str) -> Dict[str, Any]:
        """Every named path between two concepts, with roles and equivalences."""
        result, _ = await asyncio.to_thread(self._first_answer, lambda engine: engine.paths(source, target))
        return result

    @staticmethod
    def _order_by_requested_columns(
        query: Dict[str, Any],
        requested: List[str],
        compile_fn: Any,
        dialect: Optional[str],
        connection: Optional[str],
        policy_kwargs: Optional[dict] = None,
    ) -> Dict[str, Any]:
        """Rewrite ``order_by`` keys that name a requested concept path to its output column.

        Dosi orders by output column names, while an ontology caller thinks in
        the concept paths it requested (``FlightAlert.id`` comes back as
        ``alert_id``). One compile of the unordered query yields
        ``requested_columns``, the engine's own path-to-column map. Keys that
        are not requested paths, and any compile failure, leave the query as
        is: the real call then reports the engine's own error.
        """
        order_by = query.get("order_by") or []
        wanted = set(requested)
        if not any(item.get("key") in wanted for item in order_by):
            return query
        probe = {key: value for key, value in query.items() if key not in ("order_by", "limit")}
        try:
            compiled = compile_fn(probe, dialect=dialect, connection=connection, **(policy_kwargs or {}))
        except Exception:  # noqa: BLE001 - the real call reports it
            return query
        columns = {
            str(entry.get("requested")): str(entry.get("column"))
            for entry in compiled.get("requested_columns") or []
            if isinstance(entry, dict) and entry.get("requested") and entry.get("column")
        }
        rewritten = [{**item, "key": columns.get(item.get("key"), item.get("key"))} for item in order_by]
        return {**query, "order_by": rewritten}

    @staticmethod
    def _label_requested_columns(
        result: Dict[str, Any], dataset_names: Iterable[str] = ()
    ) -> tuple[List[str], List[Dict[str, Any]]]:
        """Name each output column after the concept path that requested it.

        Dosi derives output names from the join path, so ``FlightAlert.flight.number``
        comes back as ``flight_alerts_flight__flight_number``. The caller asked in
        concept paths and orders by them, so the result speaks the same spelling.
        A ``dataset.field`` request keeps the engine's name, as it does without an
        ontology, and so does a rename that would collide with another output.
        The SQL keeps the engine's aliases; ``requested_columns`` still links them.
        """
        columns = [str(column) for column in result["columns"]]
        rows = list(result["rows"])
        datasets = set(dataset_names)
        labels: Dict[str, str] = {}
        for entry in result.get("requested_columns") or []:
            if not (isinstance(entry, dict) and entry.get("requested") and entry.get("column")):
                continue
            requested = str(entry["requested"])
            if requested.split(".", 1)[0] not in datasets:
                labels.setdefault(str(entry["column"]), requested)
        renamed = [labels.get(column, column) for column in columns]
        if not labels or len(set(renamed)) != len(renamed):
            return columns, rows
        mapping = dict(zip(columns, renamed))
        return renamed, [{mapping.get(key, key): value for key, value in row.items()} for row in rows]

    def _concept_time_dimensions(self, engine: Any, dimensions: List[str]) -> set[str]:
        """Concept-path dimensions that name a time axis.

        ``engine.dimensions()`` lists only ``dataset.field`` spellings, so a
        concept path such as ``Delay.flight.scheduled_departure`` would never
        receive the requested grain. The rooting concept's ``describe`` names
        its reachable time axes.
        """
        if not callable(getattr(engine, "describe", None)):
            return set()
        dataset_names = {str(row.get("name")) for row in engine.datasets()}
        roots = {d.split(".", 1)[0] for d in dimensions if "." in d and d.split(".", 1)[0] not in dataset_names}
        found: set[str] = set()
        for root in roots:
            try:
                detail = engine.describe(root)
            except Exception:  # noqa: BLE001 - not a concept; the planner reports it
                continue
            for key in ("time_dimensions", "time_dimensions_reachable"):
                for item in detail.get(key) or []:
                    path = item.get("path") if isinstance(item, dict) else item
                    if path:
                        found.add(str(path))
        return found & set(dimensions)

    async def select(
        self,
        *,
        from_concept: str,
        fields: List[str],
        where: Optional[str] = None,
        order_by: Optional[List[str]] = None,
        limit: Optional[int] = None,
    ) -> QueryResult:
        """Record-level (detail) query rooted on one concept; fields may be concept paths."""
        identity = resolve_dosi_impersonation(self.config)
        policy_kwargs = await asyncio.to_thread(self._policy_kwargs)
        binding = await asyncio.to_thread(load_binding)
        _, handle = await asyncio.to_thread(self._first_answer, lambda engine: engine.describe(from_concept))
        engine = await asyncio.to_thread(handle.get)
        query: Dict[str, Any] = {"from": from_concept, "fields": list(fields)}
        if where:
            query["where_sql"] = where
        if order_by:
            query["order_by"] = [
                {"key": key[1:], "desc": True} if key.startswith("-") else {"key": key, "desc": False}
                for key in order_by
            ]
        if limit is not None:
            query["limit"] = int(limit)
        connection = handle.profile_name
        query = await asyncio.to_thread(
            self._order_by_requested_columns,
            query,
            list(fields),
            partial(call_dosi, engine.compile_select, identity=identity),
            self._dry_run_dialect(binding, connection),
            connection,
            policy_kwargs,
        )
        try:
            result = await asyncio.to_thread(
                call_dosi,
                engine.select,
                query,
                identity=identity,
                connection=connection,
                timeout_secs=float(self.config.timeout_seconds),
                **policy_kwargs,
            )
            self._log_query_sql(result, event="sql.dosi.execute", operation="select", connection=connection)
        except Exception as exc:  # noqa: BLE001 - mapped to typed errors below
            raise_mapped(exc, binding, requested_dimensions=list(fields))
            raise  # unreachable; raise_mapped always raises
        metadata: Dict[str, Any] = {
            "_policy_scope": self._policy_scope(policy_kwargs),
            "sql": result["sql"],
            "dialect": result["dialect"],
            "row_count": result["row_count"],
        }
        if result.get("execution_info"):
            metadata["execution_info"] = result["execution_info"]
        if result.get("requested_columns") is not None:
            metadata["requested_columns"] = result["requested_columns"]
        dataset_names = await asyncio.to_thread(lambda: [str(row.get("name")) for row in engine.datasets()])
        columns, rows = self._label_requested_columns(result, dataset_names)
        return QueryResult(columns=columns, data=rows, metadata=metadata)

    async def attribute_metrics(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Explain a metric's change over its formula (Dosi ``Engine.attribute_metrics``).

        ``request`` is Dosi's: the metric query's fields with two periods,
        ``baseline`` and ``current``, in place of one. The result is Dosi's
        ``schema_version: 3`` result, returned as is: a metric that cannot be
        attributed still has one, with a status and the issues that say why.
        """
        return await self._attribute("attribute_metrics", request)

    async def attribute_dimensions(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Explain a metric's change by the groups of its ``dimensions``
        (Dosi ``Engine.attribute_dimensions``); otherwise as ``attribute_metrics``."""
        return await self._attribute("attribute_dimensions", request)

    async def _attribute(self, method: str, request: Dict[str, Any]) -> Dict[str, Any]:
        """Run one of Dosi's two attribution tools on the engine owning the metric,
        under the same read policy and timeout as a query."""
        identity = resolve_dosi_impersonation(self.config)
        metric = str(request.get("metric") or "")
        policy_kwargs = await asyncio.to_thread(self._policy_kwargs)
        binding = await asyncio.to_thread(load_binding)
        handle = await asyncio.to_thread(self._handle_for_metric, metric)
        engine = await asyncio.to_thread(handle.get)
        try:
            return await asyncio.to_thread(
                call_dosi,
                getattr(engine, method),
                dict(request),
                identity=identity,
                connection=handle.profile_name,
                timeout_secs=float(self.config.timeout_seconds),
                **policy_kwargs,
            )
        except Exception as exc:  # noqa: BLE001 - mapped to typed errors below
            raise_mapped(
                exc,
                binding,
                requested_metrics=[metric],
                requested_dimensions=[str(d) for d in request.get("dimensions") or []],
            )
            raise  # unreachable; raise_mapped always raises

    async def validate_semantic(
        self,
        scope: str = "all",
        semantic_model_name: str = "",
        *,
        metric_names: Optional[List[str]] = None,
    ) -> ValidationResult:
        """Validate one selected model or every model in the datasource."""
        if scope not in {"all", "semantic_model"}:
            return ValidationResult(
                valid=False,
                issues=[
                    ValidationIssue(
                        severity="error",
                        message="scope must be one of: all, semantic_model",
                    )
                ],
            )

        try:
            _, handles = self._registry.snapshot()
        except SemanticCoreException as exc:
            return ValidationResult(
                valid=False,
                issues=[ValidationIssue(severity="error", message=str(exc))],
            )

        all_model_paths = [path for path, _ in handles]
        model_paths = [self.config.semantic_model_path] if self.config.semantic_model_path else list(all_model_paths)
        if semantic_model_name:
            selected, available = self._find_model_paths(model_paths, semantic_model_name)
            if len(model_paths) == 1:
                selected = model_paths
            elif not selected:
                return ValidationResult(
                    valid=False,
                    issues=[
                        ValidationIssue(
                            severity="error",
                            message=(
                                "semantic_model_not_found: semantic model "
                                f"{semantic_model_name!r} was not found; "
                                f"available: {', '.join(available) or '(none)'}"
                            ),
                            location="semantic_model",
                        )
                    ],
                )
            elif len(selected) > 1:
                return ValidationResult(
                    valid=False,
                    issues=[
                        ValidationIssue(
                            severity="error",
                            message=(
                                f"semantic model {semantic_model_name!r} is declared "
                                f"in multiple files: {', '.join(selected)}"
                            ),
                            location="semantic_model",
                        )
                    ],
                )
            model_paths = selected
        elif scope == "semantic_model" and len(model_paths) > 1:
            _, available = self._find_model_paths(model_paths, "")
            return ValidationResult(
                valid=False,
                issues=[
                    ValidationIssue(
                        severity="error",
                        message=(
                            "semantic_model_name is required for targeted validation "
                            "when multiple models exist; available: "
                            f"{', '.join(available) or '(none)'}"
                        ),
                        location="semantic_model",
                    )
                ],
            )

        inline_mapping_handles = {
            path: handle for path, handle in handles if handle.inputs[1] and handle.inputs[1] == path
        }

        def _validate_inline_mapping(handle: EngineHandle) -> dict[str, Any]:
            # A mapping that carries its model inline is not OSI model text:
            # loading its engine lowers the ontology and compiles every metric.
            try:
                engine = handle.get()
                loaded_metrics = {str(row.get("name") or "") for row in _all_metrics(engine)}
            except Exception as exc:  # noqa: BLE001 - reported as the validation issue
                return {
                    "valid": False,
                    "issues": [{"severity": "error", "code": "mapping_load_error", "message": str(exc)}],
                }
            # The engine load compiled these; they satisfy the requested-metric
            # check below but carry no per-metric SQL evidence, so they are kept
            # out of compiled_metrics.
            return {"valid": True, "issues": [], "loaded_metric_names": sorted(loaded_metrics - {""})}

        def _validate(model_path: str) -> tuple[dict[str, Any], str]:
            with open(model_path, encoding="utf-8") as fh:
                model_text = fh.read()
            inline_mapping = inline_mapping_handles.get(model_path)
            if inline_mapping is not None:
                payload = _validate_inline_mapping(inline_mapping)
            else:
                payload = dosi_validation_text_payload(
                    model_text,
                    metric_names=metric_names,
                )
            if payload.get("valid") and semantic_model_name:
                document = yaml.safe_load(model_text) or {}
                names = document_model_names(document)
                if semantic_model_name not in names:
                    payload["valid"] = False
                    payload.setdefault("issues", []).append(
                        {
                            "severity": "error",
                            "code": "semantic_model_not_found",
                            "location": "semantic_model",
                            "message": (
                                f"semantic model {semantic_model_name!r} "
                                "was not found; "
                                f"available: {', '.join(names) or '(none)'}"
                            ),
                        }
                    )
            artifact_digest = "sha256:" + hashlib.sha256(model_text.encode("utf-8")).hexdigest()
            return payload, artifact_digest

        issues: List[ValidationIssue] = []
        valid = True
        qualify = len(model_paths) > 1
        seen_hints: set[tuple[str, str]] = set()
        contract_digests: set[str] = set()
        compiled_metrics: List[Dict[str, Any]] = []
        compiled_metric_digests: Dict[str, str] = {}
        loaded_metric_names: set[str] = set()
        artifact_digests: Dict[str, str] = {}
        for model_path in model_paths:
            try:
                payload, artifact_digest = await asyncio.to_thread(_validate, model_path)
            except OSError as exc:
                valid = False
                issues.append(
                    ValidationIssue(
                        severity="error",
                        message=f"cannot read semantic model {model_path!r}: {exc}",
                    )
                )
                continue

            artifact_digests[str(Path(model_path).resolve())] = artifact_digest
            valid = valid and bool(payload.get("valid"))
            contract_digest = str(payload.get("contract_digest") or "").strip()
            if contract_digest:
                contract_digests.add(contract_digest)
            if payload.get("valid"):
                compiled_metrics.extend(payload.get("compiled_metrics") or [])
                compiled_metric_digests.update(payload.get("compiled_metric_digests") or {})
                loaded_metric_names.update(payload.get("loaded_metric_names") or [])
            prefix = f"[semantic_model_file={Path(model_path).name}] " if qualify else ""
            for severity, location, _, message, hint in validation_diagnostics(payload, seen_hints):
                detail = f"{prefix}{message}"
                issues.append(
                    ValidationIssue(
                        severity=severity or "error",
                        message=f"{detail} | {hint}" if hint else detail,
                        location=location or None,
                        repair_hint=hint,
                    )
                )

        if self.config.semantic_model_path and self.config.semantic_models_path:
            identity_issues = await asyncio.to_thread(
                self.datasource_identity_issues,
                Path(self.config.semantic_models_path),
                Path(self.config.semantic_model_path),
            )
        else:
            relevant_identity_paths = set(model_paths) if semantic_model_name or scope == "semantic_model" else None
            identity_issues = await asyncio.to_thread(
                self._cross_file_identity_issues,
                all_model_paths,
                relevant_paths=relevant_identity_paths,
            )
        issues.extend(identity_issues)
        valid = valid and not identity_issues
        if len(contract_digests) > 1:
            valid = False
            issues.append(
                ValidationIssue(
                    severity="error",
                    message=("engine_contract_mismatch: validation returned multiple authoring contract digests"),
                )
            )

        requested_metrics = list(dict.fromkeys(metric_names or []))
        compiled_names = {str(metric.get("name") or "") for metric in compiled_metrics if isinstance(metric, dict)}
        compiled_names |= loaded_metric_names
        missing_metrics = [name for name in requested_metrics if name not in compiled_names]
        if missing_metrics:
            valid = False
            issues.append(
                ValidationIssue(
                    severity="error",
                    message=(
                        "compiled_metric_not_found: validation did not compile "
                        f"requested metrics: {', '.join(missing_metrics)}"
                    ),
                    location="metrics",
                )
            )

        metadata: Dict[str, Any] = {}
        if valid:
            metadata = {
                "contract_digest": next(iter(contract_digests), ""),
                "compiled_metrics": compiled_metrics,
                "compiled_metric_digests": compiled_metric_digests,
                "artifact_sha256": artifact_digests,
                "metric_names": requested_metrics,
            }
        return ValidationResult(valid=valid, issues=issues, metadata=metadata)

    # ==================== Authoring Interface ====================
    # Explorer/editor surface; not an agent/LLM tool. The source of truth is
    # the OSI YAML file, and the native engine validates each mutation.

    def _authoring_root(self) -> str:
        """The OSI model path authoring operates on (mirrors resolve_model_file).

        An explicit ``semantic_model_path`` pins authoring to exactly that file
        so sibling models in the same directory are never touched; otherwise the
        configured ``semantic_models_path`` directory is scanned.
        """
        if self.config.semantic_model_path:
            return self.config.semantic_model_path
        if self.config.semantic_models_path:
            return self.config.semantic_models_path
        raise SemanticCoreException("dosi authoring requires semantic_model_path or semantic_models_path")

    def _author(self) -> Any:
        from datus.tools.semantic_tools.dosi.authoring import DosiMetricAuthor

        self.initialize()
        return DosiMetricAuthor(
            self._authoring_root(), load_model=lambda path: self.load_model(path, allow_invalid=True)
        )

    def read_metric_source(
        self,
        metric_name: str,
        *,
        subject_path: Optional[List[str]] = None,
    ) -> MetricSource:
        return self._author().read(metric_name)

    def write_metric_source(
        self,
        metric_name: str,
        source: str,
        *,
        subject_path: Optional[List[str]] = None,
        create: bool = False,
    ) -> MetricMutationResult:
        return self._author().write(metric_name, source, subject_path=subject_path, create=create)

    def delete_metric_source(
        self,
        metric_name: str,
        *,
        subject_path: Optional[List[str]] = None,
    ) -> MetricMutationResult:
        return self._author().delete(metric_name)

    def restore_metric_source(self, source: MetricSource) -> MetricMutationResult:
        """Restore a deleted metric to its original model file."""
        from datus.tools.semantic_tools.dosi.authoring import DosiMetricAuthor

        self.load_model(source.file_path, allow_invalid=True)
        return DosiMetricAuthor(
            source.file_path, load_model=lambda path: self.load_model(path, allow_invalid=True)
        ).write(source.name, source.text, create=True)

    # ==================== Internals ====================

    @staticmethod
    def _document_model_names(model_path: str) -> List[str]:
        return document_model_names(load_document(model_path))

    @classmethod
    def _find_model_paths(cls, model_paths: List[str], semantic_model_name: str) -> tuple[List[str], List[str]]:
        matches: List[str] = []
        available: List[str] = []
        for model_path in model_paths:
            try:
                names = cls._document_model_names(model_path)
            except (OSError, TypeError, ValueError, yaml.YAMLError):
                continue
            available.extend(names)
            if semantic_model_name and semantic_model_name in names:
                matches.append(model_path)
        return matches, sorted(set(available))

    @classmethod
    def datasource_identity_issues(
        cls, directory: Path, target: Path, *, candidate: dict[str, Any] | None = None
    ) -> List[ValidationIssue]:
        """Read live flat model identities in one datasource, scoped to the target."""
        directory = directory.resolve()
        target_path = str(target.resolve())
        try:
            paths = resolve_model_files(DosiConfig(semantic_models_path=str(directory)))
        except NoSemanticModelFilesError:
            paths = []
        return cls._cross_file_identity_issues(
            [target_path, *(path for path in paths if Path(path).resolve().is_relative_to(directory))],
            relevant_paths={target_path},
            candidate_documents={target_path: candidate} if candidate is not None else None,
            disclose_paths=False,
        )

    @classmethod
    def _cross_file_identity_issues(
        cls,
        model_paths: List[str],
        *,
        relevant_paths: Optional[set[str]] = None,
        candidate_documents: dict[str, dict[str, Any]] | None = None,
        disclose_paths: bool = True,
    ) -> List[ValidationIssue]:
        """Return global identity conflicts relevant to the validation scope."""
        paths = list(dict.fromkeys(str(Path(path).resolve()) for path in model_paths))
        if relevant_paths is not None:
            relevant_paths = {str(Path(path).resolve()) for path in relevant_paths}
            # A selected owner must be seen before conflicting siblings so it
            # participates even when several peers already share the name.
            paths.sort(key=lambda path: path not in relevant_paths)
        owners: dict[tuple[str, str], str] = {}
        issues: List[ValidationIssue] = []
        for model_path in paths:
            document = (candidate_documents or {}).get(model_path)
            if document is None:
                try:
                    document = load_document(model_path)
                except (OSError, TypeError, ValueError, yaml.YAMLError):
                    continue
            for model in iter_semantic_models(document):
                metrics = model.get("metrics")
                names = [
                    ("semantic_model", str(model.get("name") or "").strip()),
                    *(
                        ("metrics", str(metric.get("name") or "").strip())
                        for metric in (metrics if isinstance(metrics, list) else [])
                        if isinstance(metric, dict)
                    ),
                ]
                for location, name in names:
                    if not name:
                        continue
                    owner = owners.setdefault((location, name), model_path)
                    if owner == model_path or (
                        relevant_paths is not None and relevant_paths.isdisjoint({owner, model_path})
                    ):
                        continue
                    if location == "metrics":
                        message = (
                            f"duplicate_metric: {name!r} is declared in {owner!r} and {model_path!r}; "
                            "metric names must be unique within a datasource"
                            if disclose_paths
                            else f"duplicate_metric: {name!r} conflicts with another artifact in this datasource"
                        )
                    else:
                        message = (
                            f"duplicate_semantic_model: {name!r} is declared in {owner!r} and {model_path!r}"
                            if disclose_paths
                            else f"duplicate_semantic_model: {name!r} conflicts with another artifact in this datasource"
                        )
                    issues.append(ValidationIssue(severity="error", message=message, location=location))
        return issues

    def _catalog(
        self,
    ) -> tuple[tuple[tuple[str, EngineHandle], ...], Dict[str, str], Dict[str, str]]:
        with self._catalog_lock:
            signature, handles = self._registry.snapshot()
            if signature == self._catalog_signature:
                # External dependencies can change availability without changing the registry signature.
                available_paths = {path for path, _ in self._catalog_handles}
                for model_path, handle in handles:
                    try:
                        handle.get()
                    except SemanticCoreException:
                        if model_path in available_paths:
                            break
                        continue
                    if model_path not in available_paths:
                        break
                else:
                    return (
                        self._catalog_handles,
                        dict(self._metric_to_path),
                        dict(self._model_to_path),
                    )

            metric_to_path: Dict[str, str] = {}
            model_to_path: Dict[str, str] = {}
            available_handles = []
            for model_path, handle in handles:
                try:
                    engine = handle.get()
                except SemanticCoreException as exc:
                    logger.warning("Model %s is unavailable: %s", model_path, exc)
                    continue
                try:
                    model_names = self._document_model_names(model_path)
                except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
                    raise SemanticCoreException(f"cannot read semantic model {model_path!r}: {exc}") from exc
                for model_name in model_names:
                    owner = model_to_path.get(model_name)
                    if owner and owner != model_path:
                        raise AmbiguousSemanticCatalogError(
                            f"semantic model {model_name!r} is declared in {owner!r} and {model_path!r}"
                        )
                    model_to_path[model_name] = model_path
                available_handles.append((model_path, handle))
                for row in _all_metrics(engine):
                    metric_name = str(row.get("name") or "").strip()
                    if not metric_name:
                        continue
                    owner = metric_to_path.get(metric_name)
                    if owner and owner != model_path:
                        raise AmbiguousSemanticCatalogError(
                            f"metric {metric_name!r} is declared in {owner!r} "
                            f"and {model_path!r}; metric names must be unique "
                            "within a datasource"
                        )
                    metric_to_path[metric_name] = model_path

            handles = tuple(available_handles)
            self._catalog_signature = signature
            self._catalog_handles = handles
            self._metric_to_path = metric_to_path
            self._model_to_path = model_to_path
            return handles, dict(metric_to_path), dict(model_to_path)

    @staticmethod
    def _model_label(model_path: str, model_to_path: Dict[str, str]) -> str:
        names = sorted(name for name, owner in model_to_path.items() if owner == model_path)
        return names[0] if names else Path(model_path).name

    def _handle_for_metric(self, metric_name: str) -> EngineHandle:
        handles, metric_to_path, _ = self._catalog()
        model_path = metric_to_path.get(metric_name)
        if model_path is None:
            self._raise_for_unavailable_metrics([metric_name])
            candidates = ", ".join(sorted(metric_to_path))
            raise SemanticValidationException(
                SemanticValidationError(
                    code="unknown_metric",
                    metrics=[metric_name],
                    message=(f"unknown metric {metric_name!r} | candidates: {candidates or '(none)'}"),
                )
            )
        return dict(handles)[model_path]

    def _raise_for_unavailable_metrics(self, metrics: List[str]) -> None:
        """Distinguish metrics in failed models from genuinely unknown names.

        Only inspect failed models on a catalog miss. Raw declarations identify
        the affected metrics; they never make an invalid model queryable. Using
        the live handles also picks up repaired files and dependency changes.
        A loaded model leaves a metric that does not compile out of its
        catalog; asked for that metric by name, Dosi says why.
        """
        _, handles = self._registry.snapshot()
        affected: set[str] = set()
        errors: Dict[str, str] = {}
        loaded: List[tuple[str, Any]] = []
        for model_path, handle in handles:
            try:
                engine = handle.get()
            except SemanticCoreException as exc:
                error = str(exc)
            else:
                loaded.append((model_path, engine))
                continue
            try:
                document = load_document(model_path)
            except (OSError, TypeError, ValueError, yaml.YAMLError):
                # An unreadable declaration cannot establish metric ownership.
                continue
            ref = document.get("semantic_model_ref")
            if isinstance(ref, dict) and isinstance(ref.get("document"), dict):
                document = ref["document"]
            declared = {
                str(metric.get("name") or "").strip()
                for model in iter_semantic_models(document)
                for metric in model.get("metrics") or []
                if isinstance(metric, dict)
            }
            matching = declared.intersection(metrics)
            if matching:
                affected.update(matching)
                errors[model_path] = error
        if errors:
            names = [name for name in dict.fromkeys(metrics) if name in affected]
            raise SemanticValidationException(
                SemanticValidationError(
                    code="model_load_error",
                    metrics=names,
                    message=(
                        f"Cannot load semantic model for metric(s) {', '.join(names)}:\n"
                        + "\n".join(f"{path}: {error}" for path, error in errors.items())
                    ),
                    hint="Repair the semantic model definition and retry.",
                    detail={"model_errors": errors},
                )
            )
        query_error = getattr(load_binding(), "QueryError", None) if loaded else None
        for name in dict.fromkeys(metrics):
            for model_path, engine in loaded:
                try:
                    engine.metric(name)
                except Exception as exc:  # noqa: BLE001 - only a better reason: the unknown-metric error still stands
                    if query_error is None or not isinstance(exc, query_error) or exc.code == "unknown_metric":
                        continue
                    payload = validation_error_from_query_error(exc, requested_metrics=[name])
                    raise SemanticValidationException(
                        payload.model_copy(
                            update={
                                "message": f"{model_path}: {payload.message}",
                                "hint": payload.hint or "Repair the metric definition and retry.",
                                "detail": {**(payload.detail or {}), "model_path": model_path},
                            }
                        )
                    ) from exc
                break

    @staticmethod
    def _field_names_among(names: List[str], handles: tuple[tuple[str, EngineHandle], ...]) -> List[str]:
        """The names a model knows as a field, spelled ``dataset.field`` or bare.

        Asked when a name is not a metric: a field put in ``metrics`` otherwise
        comes back as an unknown metric beside the whole metric catalog, which
        reads as "pick another metric" rather than "this belongs in dimensions".
        """
        found: set[str] = set()
        for _, handle in handles:
            try:
                rows = handle.get().dimensions()
            except Exception:  # noqa: BLE001 - only a hint: the unknown-metric message still stands
                continue
            known = {str(row.get("name") or "") for row in rows if isinstance(row, dict)}
            for name in names:
                if name in known or any(full.endswith(f".{name}") for full in known):
                    found.add(name)
        return [name for name in names if name in found]

    def _handle_for_metrics(self, metrics: List[str]) -> EngineHandle:
        handles, metric_to_path, model_to_path = self._catalog()
        unknown = [name for name in dict.fromkeys(metrics) if name not in metric_to_path]
        if unknown:
            self._raise_for_unavailable_metrics(unknown)
            fields = self._field_names_among(unknown, handles)
            message = f"unknown metric(s): {', '.join(unknown)}"
            if fields:
                one = len(fields) == 1
                message += (
                    f" | {', '.join(fields)} {'is a field' if one else 'are fields'}, not "
                    f"{'a metric' if one else 'metrics'}: group by {'it' if one else 'them'} in `dimensions`, "
                    f"or use {'it' if one else 'them'} in `where`"
                )
            if len(fields) < len(unknown):
                candidates = ", ".join(sorted(metric_to_path))
                message += f" | candidates: {candidates or '(none)'}"
            raise SemanticValidationException(
                SemanticValidationError(code="unknown_metric", metrics=unknown, message=message)
            )
        if not metrics:
            raise SemanticValidationException(
                SemanticValidationError(
                    code="empty_query",
                    metrics=[],
                    message="at least one metric is required",
                )
            )
        owners = {metric_to_path[name] for name in metrics}
        if len(owners) > 1:
            details = ", ".join(
                f"{name} -> {self._model_label(metric_to_path[name], model_to_path)}" for name in dict.fromkeys(metrics)
            )
            raise SemanticValidationException(
                SemanticValidationError(
                    code="cross_semantic_model_query_unsupported",
                    metrics=list(dict.fromkeys(metrics)),
                    message=(
                        f"metrics belong to multiple semantic models: {details}; "
                        "cross-semantic-model queries are not supported"
                    ),
                )
            )
        return dict(handles)[next(iter(owners))]

    def _model_info(self, row: Dict[str, Any]) -> SemanticModelInfo:
        return SemanticModelInfo(
            name=str(row.get("name", "")),
            table_name=str(row.get("source", "")),
            platform_type="dosi",
            extra={k: v for k, v in row.items() if k not in ("name", "source")},
        )

    @staticmethod
    def _metric_payloads(model_path: str) -> Dict[str, Dict[str, Any]]:
        """Presentation metadata from the raw model; Dosi still validates it."""

        return metric_payloads(load_document(model_path))

    @staticmethod
    def _probe_compile(
        engine: Any,
        binding: Any,
        metric_name: str,
        group_by: List[Dict[str, Any]],
        *,
        dialect: Optional[str],
        connection: Optional[str],
        identity=None,
    ) -> Any:
        """Compile one discovery query and return only planner rejections."""

        try:
            call_dosi(
                engine.compile,
                {"metrics": [metric_name], "group_by": group_by},
                dialect=dialect,
                connection=connection,
                identity=identity,
            )
        except binding.QueryError as exc:
            return exc
        except Exception as exc:  # noqa: BLE001 - re-raised by raise_mapped
            raise_mapped(
                exc,
                binding,
                requested_metrics=[metric_name],
                requested_dimensions=[str(item.get("field") or "") for item in group_by],
            )
        return None

    @staticmethod
    def _effective_time_dimension(
        metric_row: Dict[str, Any],
        dataset_rows: List[Dict[str, Any]],
        dimension_rows: List[Dict[str, Any]],
    ) -> str:
        """Discover time dimensions from the engine's compiled catalog rows."""

        dimension_names = {str(row.get("name") or "") for row in dimension_rows if row.get("name")}
        explicit = str(metric_row.get("time_dimension") or "").strip()
        if explicit:
            if explicit in dimension_names:
                return explicit
            metric_datasets = [str(name) for name in metric_row.get("datasets") or [] if name]
            qualified = [
                f"{dataset}.{explicit}" for dataset in metric_datasets if f"{dataset}.{explicit}" in dimension_names
            ]
            if len(qualified) == 1:
                return qualified[0]

        metric_datasets = {str(name) for name in metric_row.get("datasets") or [] if name}
        candidates: set[str] = set()
        for dataset in dataset_rows:
            dataset_name = str(dataset.get("name") or "")
            if dataset_name not in metric_datasets:
                continue
            primary = str(dataset.get("primary_time_dimension") or "").strip()
            if not primary:
                time_dimensions = [str(name) for name in dataset.get("time_dimensions") or [] if name]
                if len(time_dimensions) == 1:
                    primary = time_dimensions[0]
            if primary:
                candidate = primary if "." in primary else f"{dataset_name}.{primary}"
                if candidate in dimension_names:
                    candidates.add(candidate)
        return next(iter(candidates)) if len(candidates) == 1 else ""

    def _dry_run_dialect(self, binding: Any, connection: Optional[str]) -> Optional[str]:
        """Dialect for compile-only calls: explicit config, else db_config type.

        With a connection profile the engine already knows the dialect; an
        agreeing explicit dialect is harmless, a conflicting one is a config
        error the engine reports. An explicitly configured dialect that the
        engine doesn't know is a config error (raise) — not silently dropped,
        which would emit DuckDB SQL for the wrong dialect. An unknown
        db_config *type* stays lenient (returns None → engine decides).
        """
        if self.config.dialect:
            resolved = resolve_engine_dialect(self.config.dialect, binding.DIALECTS)
            if resolved is None:
                raise SemanticCoreException(
                    f"unknown dialect {self.config.dialect!r}; supported: {', '.join(binding.DIALECTS)}"
                )
            return resolved
        db_config = self.config.db_config or {}
        try:
            return resolve_profile_dialect(db_config, binding.DIALECTS)
        except ValueError as exc:
            raise SemanticCoreException(str(exc)) from exc

    def _log_query_sql(self, result: Dict[str, Any], *, event: str, operation: str, connection: Optional[str]) -> None:
        """Log the SQL returned by the actual native call without recompiling."""
        logger.debug(
            event,
            datasource=self.config.datasource,
            connection=connection,
            operation=operation,
            dialect=result.get("dialect"),
            sql=result.get("sql"),
        )

    async def _execute_query(self, binding, engine, query, connection, policy_kwargs=None, *, identity=None):
        """Propagate asyncio cancellation into request-local native execution."""
        token_type = getattr(binding, "CancellationToken", None)
        token = token_type() if token_type is not None else None
        kwargs = {"connection": connection, "timeout_secs": float(self.config.timeout_seconds)}
        kwargs.update(policy_kwargs if policy_kwargs is not None else await asyncio.to_thread(self._policy_kwargs))
        if token is not None:
            kwargs["cancellation"] = token
        try:
            result = await asyncio.to_thread(call_dosi, engine.execute, query, identity=identity, **kwargs)
            self._log_query_sql(result, event="sql.dosi.execute", operation="metrics", connection=connection)
            return result
        except asyncio.CancelledError:
            if token is not None:
                token.cancel()
            raise

    @staticmethod
    def _query_time_dimensions(dimension_rows: List[Dict[str, Any]], dimensions: List[str]) -> set[str]:
        time_names = {row["name"] for row in dimension_rows if row.get("is_time")}
        return {
            name
            for name in dimensions
            if name == "metric_time" or name in time_names or any(full.endswith(f".{name}") for full in time_names)
        }

    def _build_query(
        self,
        dimension_rows: List[Dict[str, Any]],
        metric_rows: List[Dict[str, Any]],
        *,
        metrics: List[str],
        dimensions: List[str],
        time_start: Optional[str],
        time_end: Optional[str],
        time_granularity: Optional[str],
        where: Optional[str],
        limit: Optional[int],
        order_by: Optional[List[str]],
        params: Optional[Dict[str, Any]] = None,
        context_filter: Optional[str] = None,
        metric_dimensions: Callable[[str], List[Dict[str, Any]]] | None = None,
    ) -> Dict[str, Any]:
        """Assemble the engine query, requesting metric metadata only for grain guidance."""
        time_dimensions = self._query_time_dimensions(dimension_rows, dimensions)

        group_by: List[Dict[str, Any]] = []
        grain_attached = False
        requested_grain = str(time_granularity or "").strip().lower() or None
        for dimension in dimensions:
            item: Dict[str, Any] = {"field": dimension}
            if requested_grain and dimension in time_dimensions:
                item["grain"] = requested_grain
                grain_attached = True
            group_by.append(item)

        if time_granularity and not grain_attached:
            required_dimensions: list[str] = []
            if metrics and metric_dimensions is not None:
                try:
                    time_fields = [
                        {row["name"] for row in metric_dimensions(metric) if row.get("is_time")}
                        for metric in dict.fromkeys(metrics)
                    ]
                    required_dimensions = sorted(set.intersection(*time_fields))
                except Exception:  # Metadata may be unavailable for a selected metric.
                    logger.debug("Could not determine common time dimensions for grain guidance", exc_info=True)
            raise SemanticValidationException(
                SemanticValidationError(
                    code="time_grain_required",
                    metrics=list(metrics),
                    required_dimensions=required_dimensions,
                    required_time_granularity=time_granularity,
                    suggested_retry=None,
                    message=(
                        "time_granularity requires a time grouping in dimensions. Choose the business time "
                        "dimension using the metric or dataset metadata. If you only need a total over the "
                        "date range and the metric allows it, omit time_granularity."
                    ),
                )
            )

        query: Dict[str, Any] = {"metrics": list(metrics), "group_by": group_by}
        if params:
            query["params"] = dict(params)
        if where or context_filter:
            catalog = {row["name"]: row for row in metric_rows}
            query.update(
                native_filters(
                    where,
                    context_filter,
                    metric_names={name.casefold() for name in catalog},
                    result_dimensions=dimensions if _uses_window(metrics, catalog) else [],
                )
            )
        if time_start or time_end:
            time_range: Dict[str, Any] = {"start": time_start, "end": time_end}
            if not time_dimensions:
                # The reserved time name lets the engine resolve each metric's
                # effective axis and report no_primary_time_dimension or
                # metric_time_conflict itself. The Agent must not guess from
                # raw dataset membership.
                time_range["dimension"] = "metric_time"
            query["time_range"] = time_range
        if order_by:
            query["order_by"] = [
                {"key": key[1:], "desc": True} if key.startswith("-") else {"key": key, "desc": False}
                for key in order_by
            ]
        if limit is not None:
            query["limit"] = int(limit)
        return query
