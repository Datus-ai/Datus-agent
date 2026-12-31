# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Compile and evaluate a saved Dosi decision against its bound model."""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any

import dosi_engine
from dosi_engine.errors import OsiError

from datus.schemas.decision import Evaluation, Preview
from datus.tools.db_impersonation import check_impersonation_dialect, current_db_impersonation
from datus.tools.decision_files import DecisionConflict, DecisionFiles
from datus.tools.func_tool.semantic_tools import SemanticTools
from datus.tools.policy_runtime import PolicyRuntime
from datus.tools.semantic_tools.dosi.dialects import normalize_dialect
from datus.tools.semantic_tools.dosi.engine import EngineHandle, call_dosi, resolve_dosi_impersonation
from datus.tools.semantic_tools.exceptions import SemanticCoreException

# Keep only successful, unscoped IDE plans. Never retain model files, connections or sample data.
_preview_plans = {}
_plan_lock = Lock()
_MAX_PLANS = 32
_MAX_SAFE_INTEGER = 2**53 - 1
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*){0,3}")
_LOGICAL_KEY_TYPES = {
    "String": "string",
    "Integer": "integer",
    "Decimal": "number",
    "Float": "number",
    "Boolean": "boolean",
}
_COLUMN_KEY_TYPES = {
    **dict.fromkeys(
        ("char", "character", "character varying", "varchar", "nchar", "nvarchar", "text", "string"), "string"
    ),
    **dict.fromkeys(("smallint", "integer", "bigint", "tinyint", "int", "int2", "int4", "int8"), "integer"),
    **dict.fromkeys(
        ("decimal", "numeric", "float", "double", "double precision", "real", "float4", "float8"), "number"
    ),
    "bool": "boolean",
    "boolean": "boolean",
}


class EngineUnavailable(ValueError):
    pass


@contextmanager
def _engine_files(code: str, model: bytes) -> Iterator[tuple[Path, Path]]:
    lines = re.sub(r"#[^\n]*", "", code)
    if not re.match(r"\s*(?:ontology\s+[A-Za-z_]\w*\s+)?decision\b", lines) or re.search(r"(?m)^\s*use\b", lines):
        raise ValueError("Provide one self-contained static decision.")
    if not all(hasattr(dosi_engine.Engine, name) for name in ("decisions", "describe_decision", "decide")):
        raise EngineUnavailable("The installed Dosi engine does not support project decisions.")
    with TemporaryDirectory() as temp:
        source, snapshot = Path(temp) / "definition.decision", Path(temp) / "model.yml"
        source.write_text(code, encoding="utf-8")
        snapshot.write_bytes(model)
        try:
            yield source, snapshot
        except (OsiError, SemanticCoreException) as exc:
            raise ValueError(str(exc).replace(str(source.parent) + "/", "")) from exc


def _describe_subject_keys(
    engine: Any, dataset: dict[str, Any], keys: list[str], dialect: str
) -> tuple[dict[str, str], tuple[str, dict[str, str]] | None]:
    """Prefer the semantic expression's result type over its underlying column."""
    subject = dataset["name"]
    fields = [f"{subject}.{key}" for key in keys]
    types = dict.fromkeys(keys, "unknown")
    try:
        projection = engine.compile_select({"from": subject, "fields": fields, "limit": 0}, dialect=dialect)
    except (OsiError, ValueError):
        # Some valid decisions have keys that cannot be compiled as a detail query.
        projection = {}

    columns = {
        column["name"]: column.get("logical_type") for column in projection.get("output_schema", {}).get("columns", [])
    }
    aliases = {column["requested"]: column["column"] for column in projection.get("requested_columns", [])}
    for key, field in zip(keys, fields, strict=True):
        types[key] = _LOGICAL_KEY_TYPES.get(columns.get(aliases.get(field)), "unknown")

    # Only plain columns on a named table can fall back to catalog metadata.
    # Looking at expression lineage could mistake CAST(id AS TEXT) for an integer.
    table = dataset.get("source")
    direct = {}
    if isinstance(table, str) and _TABLE_NAME.fullmatch(table):
        for field in dataset.get("fields", []):
            name = field["name"]
            expr = field.get("expr") or name
            if name in types and types[name] == "unknown" and _IDENTIFIER.fullmatch(expr):
                direct[name] = expr
    return types, (table, direct) if direct else None


def describe(store: DecisionFiles, code: str, model: bytes, as_of: str, *, source_name: str) -> dict[str, Any]:
    with _engine_files(code, model) as (source, snapshot):
        engine = dosi_engine.Engine(model_path=str(snapshot))
        decisions = engine.decisions(str(source))
        if len(decisions) != 1:
            raise ValueError("Each file must define exactly one decision.")
        view = engine.describe_decision(str(source), decisions[0]["name"], as_of=as_of)
        binding = store.config.services.datasources[source_name]
        # Dosi attaches SQLite databases through its DuckDB storage connector.
        dialect = normalize_dialect(binding.type)
        if dialect == "sqlite":
            dialect = "duckdb"
        for read in view["reads"]["metrics"]:
            if not read.get("query"):
                raise ValueError(f"Could not plan metric {read['metric']}.")
            engine.compile(read["query"], dialect=dialect)
        if store.scope and (store.scope.effective.metrics or store.scope.effective.subjects_by_datasource is not None):
            semantic = SemanticTools(
                store.config,
                sub_agent_name=store.scope.name,
                initialize_runtime=False,
                enforce_metric_scope=True,
                runtime_db_context_provider=lambda: {"datasource": source_name},
            )
            with store.scope.activate():
                denied = semantic._check_metric_scope(
                    [read["metric"] for read in view["reads"]["metrics"]], model_path=snapshot
                )
            if denied:
                raise ValueError(denied.error)
        dataset = engine.dataset(view["subject"])
        keys = dataset.get("primary_key") or []
        if not keys:
            raise ValueError("The decision subject needs a project dataset with a primary key.")
        key_types, catalog = _describe_subject_keys(engine, dataset, keys, dialect)
        return {
            "decisionName": view["name"],
            "subjectKeyTypes": key_types,
            "_subjectKeyCatalog": catalog,
            "subjectKeys": keys,
            "tree": view["tree"],
            "paramSchema": view["inputs"]["params"],
        }


def _plan(store: DecisionFiles, slug: str, as_of: str) -> tuple[dict[str, Any], str, bytes]:
    files, source, model = store.snapshot(slug)
    binding = store.config.services.datasources[source]
    digest = files["previewDigest"]
    # Re-read the binding and files on every request. Scope and policy checks
    # must never be served from a cache, even for identical file contents.
    key = (store.root, digest, binding.type, as_of)
    with _plan_lock:
        plan = _preview_plans.get(key) if store.scope is None else None
    if plan is None:
        plan = describe(store, files["code"], model, as_of, source_name=source)
        if store.scope is None and len(files["code"]) <= 128 * 1024:
            with _plan_lock:
                if len(_preview_plans) >= _MAX_PLANS and key not in _preview_plans:
                    _preview_plans.pop(next(iter(_preview_plans)))
                _preview_plans[key] = plan
    return {**files, **plan}, source, model


def detail(
    store: DecisionFiles, slug: str, *, resolve_catalog_types: bool = False, locale: str | None = None
) -> dict[str, Any]:
    view, source, _ = _plan(store, slug, date.today().isoformat())
    catalog = view.pop("_subjectKeyCatalog")
    default_locale = view.pop("defaultLocale")
    labels_by_locale = view.pop("labelsByLocale")
    requested = next(
        (labels for tag, labels in labels_by_locale.items() if locale and tag.lower() == locale.lower()), {}
    )
    view["labels"] = requested or labels_by_locale.get(default_locale, {"names": {}, "parameters": {}, "rules": {}})
    if resolve_catalog_types and catalog:
        table, fields = catalog
        # Read metadata only for the resolved datasource, outside the plan cache.
        from datus.api.services.database_service import DatasourceService

        service = DatasourceService(store.config)
        try:
            detail = service.get_table_schema(table, datasource=source)
        finally:
            service.close()
        if detail.success and detail.data:
            physical = {column.name: column.type for column in detail.data.table.columns}
            types = dict(view["subjectKeyTypes"])
            for key, column in fields.items():
                kind = re.sub(r"\([^)]*\)", "", physical.get(column, "").lower()).strip()
                types[key] = _COLUMN_KEY_TYPES.get(kind.removesuffix(" unsigned"), "unknown")
            view["subjectKeyTypes"] = types
    return view


def evaluate(
    store: DecisionFiles, slug: str, body: Evaluation, policy_context: Any, *, file_digest: str | None = None
) -> dict[str, Any]:
    """Run a published decision or a scoped Chat trial pinned to a saved definition."""
    view, source, model = _plan(store, slug, body.as_of.isoformat())
    if store.scope is not None and view["fileDigest"] != file_digest:
        raise DecisionConflict("The decision changed. Read the current definition before previewing it.")
    return _evaluate(store, view, source, model, body, policy_context)


def preview(store: DecisionFiles, slug: str, body: Preview, policy_context: Any) -> dict[str, Any]:
    view, source, model = _plan(store, slug, body.as_of.isoformat())
    if view["previewDigest"] != body.digest:
        raise DecisionConflict("The decision or its model changed. Refresh the file and try again.")
    return _evaluate(store, view, source, model, body, policy_context)


def _evaluate(
    store: DecisionFiles, view: dict[str, Any], source: str, model: bytes, body: Evaluation, policy_context: Any
) -> dict[str, Any]:
    if store.scope is not None:
        # Dosi may read subject fields and joins beyond the declared metrics.
        # Project file access alone cannot authorize these warehouse reads.
        scope = store.scope.effective
        if (
            source != scope.datasource
            or (scope.tables_by_datasource or {}).get(source) != "*"
            or scope.metrics
            or scope.subjects_by_datasource is not None
        ):
            raise ValueError("Decision preview requires full table and metric access to the selected datasource.")
    if set(body.keys) != set(view["subjectKeys"]):
        raise ValueError("Provide all and only the subject's primary key fields.")
    if any(isinstance(v, list) and (not 1 <= len(v) <= 100 or len(body.keys) != 1) for v in body.keys.values()):
        raise ValueError("Provide up to 100 sample keys or one complete composite key.")
    policy_required = PolicyRuntime(store.config).protects_raw_reads(policy_context, datasource=source)
    schema = view["paramSchema"]
    types = {"number": (float, int), "string": (str,), "bool": (bool,), "any": (float, int, str, bool, type(None))}
    for key, value in body.params.items():
        spec = schema.get(key)
        if not spec or type(value) not in types.get(spec["type"], ()):
            raise ValueError(f"Invalid parameter: {key}")
        if (bounds := spec.get("range")) and not bounds[0] <= value <= bounds[1]:
            raise ValueError(f"Parameter {key} is outside its range.")
    check_impersonation_dialect(store.config.current_db_config(source), source, current_db_impersonation())
    context = store.config.runtime_db_context()
    if context.get("datasource") != source:
        context = {"datasource": source}
    semantic = SemanticTools(
        store.config,
        initialize_runtime=False,
        runtime_db_context_provider=lambda: context,
        policy_context_provider=lambda: policy_context,
    )
    profile = semantic.runtime_connection_config()
    if not profile.db_config:
        raise ValueError("Decision datasource unavailable.")
    identity = resolve_dosi_impersonation(profile)
    with _engine_files(view["code"], model) as (definition, snapshot):
        handle = EngineHandle(profile.model_copy(update={"semantic_model_path": str(snapshot)}))
        decide = handle.get().decide
        policy_kwargs = {}
        if policy_required:
            if "policy_required" not in signature(decide).parameters:
                raise EngineUnavailable("The installed Dosi engine cannot apply the required read policy to decisions.")
            policy = semantic._bind_dosi_read()
            if policy is None:
                raise ValueError("Decision preview cannot apply the required read policy.")
            policy_kwargs = {"policy": policy, "policy_required": True}
        result = call_dosi(
            decide,
            {
                "decisions": str(definition),
                "name": view["decisionName"],
                "params": body.params,
                "keys": body.keys,
                "as_of": body.as_of.isoformat(),
                "max_subjects": 100,
                "production": False,
            },
            identity=identity,
            connection=handle.profile_name,
            timeout_secs=profile.timeout_seconds,
            **policy_kwargs,
        )
    # A numeric database key may be wider than a browser's exact integer range.
    for row in result["subjects"]:
        for field, value in row["key"].items():
            if isinstance(value, int) and abs(value) > _MAX_SAFE_INTEGER:
                row["key"][field] = str(value)
    return {
        "total": result["total"],
        "counts": result["counts"],
        "subjects": result["subjects"],
    }
