# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
"""Compile saved metric recipes and execute them through the enforced read path."""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pyarrow as pa

from datus.schemas.analysis_artifacts import QueryBrief, SubjectRefs
from datus.schemas.gen_visual_dashboard_models import QueryTemplateMetaFile, TemplateParamDecl
from datus.schemas.gen_visual_report_models import ColumnSemanticType, QueryColumnMeta, QueryResultFile
from datus.schemas.metric_artifact_query import MetricQueryFile, MetricQueryRequest, ParamRef
from datus.tools.db_tools.connection_scope import connection_scope
from datus.tools.func_tool.base import FuncToolResult
from datus.tools.registry.contracts import tool_contract
from datus.utils.artifact_datasource import artifact_reference_key
from datus.utils.async_utils import run_async
from datus.utils.exceptions import DatusException, ErrorCode
from datus.utils.metric_artifact_models import resolve_metric_query_snapshot


def _arrow_column_type(dtype: pa.DataType) -> ColumnSemanticType:
    """Keep the projected semantic type when no values are available."""
    if pa.types.is_boolean(dtype):
        return "boolean"
    if pa.types.is_integer(dtype):
        return "integer"
    if pa.types.is_floating(dtype) or pa.types.is_decimal(dtype):
        return "number"
    if pa.types.is_date(dtype) or pa.types.is_timestamp(dtype):
        return "date"
    return "string"


def _bound(value: Any, params: dict[str, Any]) -> Any:
    if isinstance(value, ParamRef):
        if value.param not in params:
            raise ValueError(f"missing metric query parameter {value.param!r}")
        return params[value.param]
    return value


def _literal(value: Any) -> str:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError("filter numbers must be finite")
        return str(value)
    if isinstance(value, str):
        if "\\" in value or "\x00" in value:
            raise ValueError("filter strings cannot contain backslashes or NUL")
        return "'" + value.replace("'", "''") + "'"
    raise ValueError("filter values must be strings, finite numbers or booleans")


def metric_query_arguments(query: MetricQueryRequest, params: dict[str, Any]) -> dict[str, Any]:
    """Only bind values; identifiers and operators come from the saved schema."""
    clauses = []
    operators = {"eq": "=", "ne": "<>", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}
    for item in query.filters:
        value = _bound(item.value, params)
        if isinstance(item.value, ParamRef) and value is None:
            continue  # An omitted optional slicer imposes no predicate.
        if item.op in {"is_null", "is_not_null"}:
            clauses.append(f"{item.dimension} IS {'NOT ' if item.op == 'is_not_null' else ''}NULL")
        elif item.op in {"in", "not_in"}:
            if not isinstance(value, list):
                raise ValueError(f"{item.op} requires an array")
            if not value:
                clauses.append("1 = 0" if item.op == "in" else "1 = 1")
            else:
                clauses.append(
                    f"{item.dimension} {'NOT IN' if item.op == 'not_in' else 'IN'} ({', '.join(map(_literal, value))})"
                )
        elif value is None:
            if item.op not in {"eq", "ne"}:
                raise ValueError("null only supports eq/ne filters")
            clauses.append(f"{item.dimension} IS {'NOT ' if item.op == 'ne' else ''}NULL")
        else:
            clauses.append(f"{item.dimension} {operators[item.op]} {_literal(value)}")
    return {
        "metrics": [query.metric.name],
        "dimensions": query.dimensions,
        "time_start": _bound(query.time_start, params),
        "time_end": _bound(query.time_end, params),
        "time_granularity": query.time_granularity,
        "where": " AND ".join(f"({clause})" for clause in clauses) or None,
        "order_by": query.order_by or None,
        "limit": query.limit,
        "params": {
            key: _bound(value, params)
            for key, value in query.metric_params.items()
            if not isinstance(value, ParamRef) or _bound(value, params) is not None
        },
        "dry_run": True,
    }


def execute_metric_artifact_query(
    query: MetricQueryRequest,
    *,
    semantic_tools,
    db_tool,
    project_root: Path,
    params: dict[str, Any] | None = None,
    policy_context: dict[str, Any] | None = None,
    saved: MetricQueryFile | None = None,
    saved_columns: list[QueryColumnMeta] | None = None,
) -> tuple[QueryResultFile, dict[str, Any]]:
    """The engine owns calculation; DBFuncTool owns warehouse read enforcement."""
    from datus.tools.func_tool.report_artifact_tools import _infer_column_type, _normalize_value
    from datus.utils.artifact_datasource import artifact_identity, saved_artifact_context
    from datus.utils.artifact_insight import query_lineage

    if saved is not None:
        from datus.utils.artifact_datasource import runtime_artifact_query

        saved = runtime_artifact_query(db_tool.agent_config, saved)
    runtime = semantic_tools.runtime
    if runtime is None:
        raise ValueError("metric runtime unavailable")
    if saved:
        # The caller selects the project runtime for previews or a frozen
        # runtime for published queries. Reuse the captured subject identity;
        # the selected compiler validates the query's dimensions and metric.
        detail = saved.metric_detail
    else:
        detail_result = semantic_tools.metric_record(name=query.metric.name, path=query.metric.path)
        if not detail_result.success:
            raise ValueError(detail_result.error or "failed to resolve metric record")
        detail = detail_result.result
        if not isinstance(detail, dict) or detail.get("name") != query.metric.name:
            raise ValueError("metric identity could not be resolved")
        if not detail.get("path"):
            raise ValueError(
                "metric has no available knowledge-base subject path; saving a metric query requires an indexed "
                "subject identity — verify knowledge-base sync and metric access "
                "(changing metric.path cannot resolve this)"
            )
        if detail.get("path") != query.metric.path:
            raise ValueError(
                "metric subject path does not match the indexed identity; inspect the metric with get_metric "
                "to verify its subject path"
            )
    # Binding errors can list catalog candidates, so new saves must verify scope and identity first.
    binding = runtime.artifact_metric_binding(query.metric.name)
    model_path = Path(binding["model_path"]).resolve()
    # Absolute Studio paths are never persisted or accepted from a viewer.
    relative_path = model_path.relative_to(project_root.resolve()).as_posix()
    model_bytes = model_path.read_bytes()
    if hashlib.sha256(model_bytes).hexdigest() != binding["model_revision"]:
        raise ValueError("Metric model changed after binding. Retry the query.")
    if not saved:
        allowed_dimensions = {item.get("name") for item in detail.get("dimensions", []) if isinstance(item, dict)}
        if any(item.dimension not in allowed_dimensions for item in query.filters):
            raise ValueError("filter dimension is not queryable for this metric")
        from datus.agent.node.visual_artifact._insight_snapshot import _metric_match

        match = _metric_match(run_async(runtime.lineage_graph()), query.metric.name)
        if match is not None:
            detail = {**detail, "definition": match[1].get("detail", {})}
    values = {name: None for name in query.parameter_names()}
    values.update(params or {})
    from datus.tools.policy_runtime import PolicyRuntime
    from datus.tools.read_observer import ReadObservation, notify_read

    # Match the SQL read path: an explicit empty context must not inherit tool privileges.
    effective_policy_context = db_tool.policy_context if policy_context is None else policy_context
    config = getattr(db_tool, "agent_config", None)
    policies = PolicyRuntime(config)
    datasource = binding["datasource"]
    native_required = policies.has_bound_read_provider and policies.requires_bound_read(
        effective_policy_context, datasource=datasource
    )
    datasets = binding.get("datasets")
    resolved_datasets = (
        set(datasets)
        if isinstance(datasets, list) and datasets and all(isinstance(name, str) for name in datasets)
        else None
    )
    arguments = metric_query_arguments(query, values)
    decision = policies.before_metric_read(
        datasets=resolved_datasets,
        where=arguments.get("where"),
        policy_context=effective_policy_context,
        datasource=datasource,
        native_sql_execution=native_required,
    )
    if not decision.allowed:
        raise DatusException(ErrorCode.POLICY_DENIED, message=decision.reason or "Metric policy denied the query")
    arguments["where"] = decision.where
    notify_read(
        ReadObservation(
            phase="metric_compile",
            agent_config=config,
            policy_context=effective_policy_context,
            datasource=binding["datasource"],
            applied_policy_ids=tuple(decision.applied_policies),
            runtime_names=policies.runtime_names,
        )
    )
    compile_query = runtime.compile_for_sql_execution if native_required else runtime.query_metrics
    arguments["expected_model"] = (binding["model_path"], binding["model_revision"])
    arguments["expected_ontology_signature"] = binding.get("ontology_signature")
    compiled = run_async(compile_query(**arguments))
    sql = (compiled.metadata or {}).get("sql")
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("metric engine returned no compiled SQL")
    config = getattr(runtime, "config", None)
    db_config = getattr(config, "db_config", None)
    coordinates = saved.execution_context if saved else None
    if not coordinates and isinstance(db_config, dict):
        from datus.schemas.database_context import DatabaseExecutionContext

        coordinates = DatabaseExecutionContext.from_mapping({**db_config, "datasource": datasource}).to_dict()
    connector = (
        db_tool.connector_for_execution_context(coordinates) if coordinates else db_tool._get_connector(datasource)
    )
    # A file-backed connector may release its lock after every operation.
    # Keep the successful EXPLAIN and the read on the same file state.
    with getattr(connector, "guarded_read_scope", nullcontext)():
        oversize = db_tool.guard_estimated_rows(sql, connector)
        if oversize is not None:
            raise ValueError(oversize.error)
        result = db_tool.execute_read_enforced(
            sql, connector, datasource=datasource, result_format="arrow", policy_context=effective_policy_context
        )
    if not result.success:
        if getattr(result, "error_code", None) == ErrorCode.DB_FILE_LOCKED.code:
            raise DatusException(ErrorCode.DB_FILE_LOCKED)
        if getattr(result, "error_code", None) == ErrorCode.POLICY_DENIED.code:
            raise DatusException(ErrorCode.POLICY_DENIED, result.error)
        raise ValueError(result.error or "metric query execution failed")
    table = result.sql_return
    if not hasattr(table, "column_names") or not hasattr(table, "to_pylist"):
        raise ValueError("metric execution must return an Arrow result with projection columns")
    names = list(table.column_names)
    raw_rows = table.to_pylist()
    if not isinstance(raw_rows, list) or any(not isinstance(row, dict) for row in raw_rows):
        raise ValueError("metric execution must return complete dictionary rows")
    if len(raw_rows) > query.limit:
        raise ValueError("metric execution exceeded the saved row limit")
    rows = [{key: _normalize_value(value) for key, value in row.items()} for row in raw_rows]
    columns = [
        QueryColumnMeta(
            name=name,
            type=(
                _infer_column_type([row.get(name) for row in rows[:200]])
                if rows
                else _arrow_column_type(table.schema.field(index).type)
            ),
        )
        for index, name in enumerate(names)
    ]
    if not columns:
        # Some adapters infer the Arrow schema from rows. Only a confirmed
        # empty dashboard read can reuse the saved projection, including groups.
        if rows or getattr(result, "row_count", None) != 0 or not saved_columns:
            raise ValueError("metric engine returned no output columns")
        columns = saved_columns

    from datus.tools.func_tool._visual_artifact_helpers import utc_now_iso

    # Metric policies inject private scope values before compilation. Keep that
    # SQL inside the trusted execution path, never in shareable artifact files
    # or query responses. The recipe remains sufficient for reader-side queries.
    public_sql = None if policies.has_metric_policies else sql
    payload = QueryResultFile(
        executed_at=utc_now_iso(),
        **artifact_identity(db_tool.agent_config, datasource),
        execution_context=saved_artifact_context(
            db_tool.agent_config, datasource, db_tool.execution_context(connector, datasource)
        ),
        row_count=len(rows),
        columns=columns,
        rows=rows,
        sql=public_sql,
        source={"kind": "metric", "metric": query.metric.model_dump()},
    )
    tables = query_lineage(sql, None, datasource).tables
    return payload, {
        **artifact_identity(db_tool.agent_config, datasource),
        "execution_context": payload.execution_context,
        "model_path": relative_path,
        "model_revision": binding["model_revision"],
        "model_snapshot": model_bytes.decode("utf-8"),
        "metric_detail": detail,
        "metric_tables": tables,
        "captured_at": payload.executed_at,
        "generated_sql": public_sql,
    }


def execute_published_metric_query(
    query: MetricQueryFile,
    *,
    runtime_config,
    db_tool,
    params,
    policy_context,
    saved_columns: list[QueryColumnMeta] | None = None,
):
    """Compile only the artifact's frozen model, including standalone dashboards."""
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace

    from datus.tools.semantic_tools.dosi import DosiRuntime
    from datus.utils.artifact_datasource import runtime_artifact_query

    query = runtime_artifact_query(db_tool.agent_config, query)
    if query.model_snapshot is None:
        raise ValueError("METRIC_MODEL_SNAPSHOT_MISSING: republish a metric query with its semantic model snapshot")
    with TemporaryDirectory(prefix="datus-metric-query-") as directory:
        root = Path(directory)
        model = root / query.model_path
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(query.model_snapshot.encode("utf-8"))
        config = runtime_config.model_copy(
            update={
                "semantic_model_path": str(model),
                "semantic_models_path": None,
                "ontology_dir": None,
                "ontology_path": None,
                "mapping_path": None,
                "mapping_references": [],
                "datasource": query.datasource,
                "connection": query.datasource,
            }
        )
        return execute_metric_artifact_query(
            query,
            semantic_tools=SimpleNamespace(runtime=DosiRuntime(config)),
            db_tool=db_tool,
            project_root=root,
            params=params,
            policy_context=policy_context,
            saved=query,
            saved_columns=saved_columns,
        )


class MetricArtifactToolsMixin:
    """Common save implementation for report snapshots and dashboard recipes."""

    def _validate_metric_queries(self, kind: str) -> str | None:
        """Check complete tool-produced bundles before declaring render success."""
        try:
            metric_revisions: dict[tuple[str, tuple[str, ...], str], str] = {}
            model_revisions: dict[tuple[str, str], str] = {}
            for path in self.queries_dir.glob("*.metric.json"):
                saved = MetricQueryFile.model_validate_json(path.read_text(encoding="utf-8"))
                if saved.model_snapshot_path is not None:
                    resolve_metric_query_snapshot(saved, artifact_dir=self.queries_dir.parent)
                identity = (
                    artifact_reference_key(saved, self._db_func_tool.agent_config),
                    tuple(saved.metric.path),
                    saved.metric.name,
                )
                previous_revision = metric_revisions.setdefault(identity, saved.model_revision)
                if previous_revision != saved.model_revision:
                    raise ValueError(
                        "one artifact cannot mix model revisions of the same metric; resave all its queries"
                    )
                model_identity = (artifact_reference_key(saved, self._db_func_tool.agent_config), saved.model_path)
                previous_model_revision = model_revisions.setdefault(model_identity, saved.model_revision)
                if previous_model_revision != saved.model_revision:
                    raise ValueError("one artifact cannot mix revisions of the same model; resave its metric queries")
                name = path.name.removesuffix(".metric.json")
                if saved.name != name or any(
                    (self.queries_dir / f"{name}{suffix}").exists() for suffix in (".sql", ".sql.j2")
                ):
                    raise ValueError(f"{name}: metric identity or exclusive source mismatch")
                brief = QueryBrief.model_validate_json(
                    (self.queries_dir / f"{name}.brief.json").read_text(encoding="utf-8")
                )
                if brief.name != name or brief.uses.metrics != [saved.metric]:
                    raise ValueError(f"{name}: metric attribution mismatch")
                if kind == "report":
                    result = QueryResultFile.model_validate_json(
                        (self.queries_dir / f"{name}.json").read_text(encoding="utf-8")
                    )
                    if (
                        saved.parameter_names()
                        or artifact_reference_key(result, self._db_func_tool.agent_config)
                        != artifact_reference_key(saved, self._db_func_tool.agent_config)
                        or result.sql != saved.generated_sql
                        or (result.source or {}).get("kind") != "metric"
                        or (result.source or {}).get("metric") != saved.metric.model_dump()
                    ):
                        raise ValueError(f"{name}: metric result does not match its recipe")
                else:
                    meta = QueryTemplateMetaFile.model_validate_json(
                        (self.queries_dir / f"{name}.params.json").read_text(encoding="utf-8")
                    )
                    if (
                        meta.slug != name
                        or artifact_reference_key(meta, self._db_func_tool.agent_config)
                        != artifact_reference_key(saved, self._db_func_tool.agent_config)
                        or saved.parameter_names() != {p.name for p in meta.params}
                    ):
                        raise ValueError(f"{name}: metric parameters do not match its recipe")
        except (OSError, ValueError) as exc:
            return f"Invalid saved metric query: {exc}"
        return None

    @tool_contract(access="restricted", direct_call=False)
    def save_metric_query(
        self, name: str, query: dict[str, Any], goal: str, hypothesis: str, caveats: str = "", report_slug: str = ""
    ) -> FuncToolResult:
        """Save a report using ONE existing metric, never authored SQL.

        query: metric {path, name}, dimensions, time_start/time_end,
        time_granularity, filters [{dimension, op, value}], order_by, limit,
        metric_params. The metric {path, name} must match the indexed knowledge-base
        subject identity from list_metrics or get_metric. Use get_metric to inspect capabilities first.
        Returns complete-result data_ref, columns and a small row preview.
        """
        return self._save_metric_artifact(name, query, goal, hypothesis, caveats, None, None, report_slug)

    @tool_contract(access="restricted", direct_call=False)
    def save_metric_query_template(
        self,
        name: str,
        query: dict[str, Any],
        goal: str,
        hypothesis: str,
        params: list[dict[str, Any]],
        sample_params: dict[str, Any],
        caveats: str = "",
        dashboard_slug: str = "",
    ) -> FuncToolResult:
        """Save a live dashboard query using ONE metric.

        Same query fields as save_metric_query. Bind value fields with
        {"param": "start_date"}; params declares name/type/required; sample_params
        supplies typed trial values. Metric names and dimensions cannot be bound.
        The metric {path, name} must match the indexed knowledge-base subject
        identity from list_metrics or get_metric.
        """
        return self._save_metric_artifact(name, query, goal, hypothesis, caveats, params, sample_params, dashboard_slug)

    @connection_scope(owner_attr="_db_func_tool")
    def _save_metric_artifact(
        self, name, query, goal, hypothesis, caveats, params, sample_params, slug
    ) -> FuncToolResult:
        """Persist a metric recipe and query result, then refresh the manifest timestamp."""
        from datus.api.services.dashboard_service import _validate_params
        from datus.tools.func_tool._visual_artifact_helpers import staged_query_files, touch_manifest_after_save
        from datus.tools.func_tool.report_artifact_tools import _MAX_QUERY_BYTES, _atomic_write_text

        kind = "dashboard" if params is not None else "report"
        error = self.target.select(slug)
        if error is not None:
            return error
        if self._semantic_tools is None:
            return FuncToolResult(
                success=0, error="semantic tools unavailable; inspect metric configuration before saving"
            )
        try:
            request = MetricQueryRequest.model_validate(query)
            declarations = [TemplateParamDecl.model_validate(item) for item in params or []]
            if len({item.name for item in declarations}) != len(declarations):
                raise ValueError("duplicate parameter declaration")
            if request.parameter_names() != {item.name for item in declarations}:
                raise ValueError("declared parameters must match the recipe's value bindings")
            values = _validate_params(declarations, sample_params or {})
            brief = QueryBrief(
                name=name, hypothesis=hypothesis.strip(), uses=SubjectRefs(metrics=[request.metric]), caveats=caveats
            )
            # Validate the identity and metadata before touching the warehouse.
            if not goal.strip():
                raise ValueError("goal must be non-empty")
            payload, binding = execute_metric_artifact_query(
                request,
                semantic_tools=self._semantic_tools,
                db_tool=self._db_func_tool,
                # Metric paths identify their source model, independently of
                # the writable artifact directory where its snapshot is saved.
                project_root=Path(self.agent_config.project_root),
                params=values,
            )
            model_content = binding.pop("model_snapshot")
            suffix = Path(binding["model_path"]).suffix.lower()
            model_relative = f"models/{binding['model_revision'][:16]}{suffix}"
            saved = MetricQueryFile(
                **request.model_dump(),
                name=name,
                goal=goal.strip(),
                **binding,
                schema_version="1.1",
                model_snapshot_path=model_relative,
            )
            # Validate the captured bytes before publishing a reference to them.
            resolve_metric_query_snapshot(saved, files={model_relative: model_content})
            files = {
                f"{name}.metric.json": saved.model_dump_json(indent=2, exclude_none=True),
                f"{name}.brief.json": json.dumps(brief.model_dump(exclude_none=True), ensure_ascii=False, indent=2),
            }
            if kind == "report":
                files[f"{name}.json"] = payload.model_dump_json(indent=2)
                if len(files[f"{name}.json"].encode("utf-8")) > _MAX_QUERY_BYTES:
                    raise ValueError("Query result exceeds the 5 MB limit. Aggregate or lower limit before saving.")
            else:
                meta = QueryTemplateMetaFile(
                    slug=name,
                    description=goal.strip(),
                    datasource_id=payload.datasource_id,
                    execution_context=payload.execution_context,
                    params=declarations,
                    columns=payload.columns,
                    sample_params=values,
                    sample_row_count=payload.row_count,
                    saved_at=payload.executed_at,
                )
                files[f"{name}.params.json"] = meta.model_dump_json(indent=2)
            if sum(len(value.encode("utf-8")) for value in [*files.values(), model_content]) > 20 * 1024 * 1024:
                raise ValueError("metric query files exceed the 20 MB limit; aggregate or lower limit")
            artifact_dir = self.queries_dir.parent
            model_file = artifact_dir / model_relative
            if not model_file.resolve().is_relative_to(artifact_dir.resolve()):
                raise ValueError("metric model snapshot escapes the artifact directory")
            # Publish the model before its recipe; reuse matching bytes, reject collisions.
            try:
                _atomic_write_text(model_file, model_content, overwrite=False)
            except FileExistsError:
                resolve_metric_query_snapshot(saved, artifact_dir=artifact_dir)
            with staged_query_files(self.queries_dir, name, remove_suffixes=(".sql", ".sql.j2")) as staging:
                for filename, content in files.items():
                    _atomic_write_text(staging / filename, content + "\n")
            if kind == "report":
                from datus.utils.artifact_preview import cache_result_metadata

                cache_result_metadata(self.queries_dir / f"{name}.json", files[f"{name}.json"] + "\n")
            artifact_dir = self.dashboard_dir if kind == "dashboard" else self.report_dir
            warning = touch_manifest_after_save(artifact_dir / "manifest.json", timestamp=payload.executed_at)
            return self.target.record_mutation(
                FuncToolResult(
                    result={
                        "name": name,
                        "source_kind": "metric",
                        "metric_path": (self.queries_dir / f"{name}.metric.json")
                        .relative_to(self._project_root)
                        .as_posix(),
                        "data_ref": f"queries/{name}",
                        "columns": [column.model_dump() for column in payload.columns],
                        "row_count": payload.row_count,
                        "preview_rows": payload.rows[:3],
                        "manifest_warning": warning,
                    }
                )
            )
        except Exception as exc:
            return FuncToolResult(success=0, error=f"Metric query was not saved: {exc}")
