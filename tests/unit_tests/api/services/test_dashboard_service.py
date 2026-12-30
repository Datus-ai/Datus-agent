# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Unit tests for ``datus.api.services.dashboard_service`` — CI level, zero external deps.

Covers the on-disk artifact bundle walk, the on-disk template-pair loader,
and the agent-only branches of ``DashboardService.run_query``:

* ``published_version is None`` (IDE live-edit preview) feeds the render
  from ``dashboards/<slug>/queries/<slug>.{sql.j2,params.json}``.
* ``published_version`` set with no ``published_template_loader`` is
  rejected with ``INVALID_PUBLISHED_VERSION`` — the agent-only deployment
  has no Postgres snapshot table, so the loader injection seam is the
  only way to enable that branch.

The Datus-backend-side wrapper covers the published-snapshot path
through its own ``tests/unit/test_dashboard_service_run_query.py``.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import anyio
import duckdb
import pytest

from datus.api.services.dashboard_service import (
    DashboardService,
    _coerce_param_value,
    _load_local_template_pair,
    _validate_params,
)
from datus.schemas.gen_visual_dashboard_models import TemplateParamDecl
from datus.tools.db_tools.config import DuckDBConfig
from datus.tools.db_tools.duckdb_connector import DuckdbConnector
from datus.utils.exceptions import ErrorCode


def _artifact_config():
    config = MagicMock()
    config.services.datasources = {"warehouse": SimpleNamespace(datasource_id="")}
    return config


_SAMPLE_SQL_J2 = "SELECT * FROM sales WHERE region = :region;\n"
_SAMPLE_META = {
    "slug": "by_region",
    "description": "Sales by region",
    "datasource": "warehouse",
    "params": [{"name": "region", "type": "string", "required": True}],
    "columns": [{"name": "region", "type": "string"}, {"name": "amount", "type": "number"}],
    "sample_params": {"region": "APAC"},
    "sample_row_count": 1,
    "saved_at": "2026-05-20T00:00:00Z",
}
_SAMPLE_MANIFEST = {
    "slug": "demo",
    "name": "Demo Dashboard",
    "description": "Just a demo",
    "kind": "dashboard",
    "created_at": "2026-05-20T00:00:00Z",
}
_SAMPLE_APP_JSX = "import React from 'react';\nexport default function App() { return null; }\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message, policy_code, expected_code",
    [
        ("connector failed", None, "METRIC_QUERY_FAILED"),
        ("compiler failed", None, "METRIC_QUERY_FAILED"),
        ("METRIC_MODEL_SNAPSHOT_MISSING", None, "METRIC_MODEL_SNAPSHOT_MISSING"),
        ("read denied", ErrorCode.POLICY_DENIED, "POLICY_DENIED"),
    ],
)
async def test_metric_failure_logs_traceback_only_for_unexpected_errors(
    monkeypatch, message, policy_code, expected_code
):
    from datus.api.services import dashboard_service

    error = ValueError(message)
    error.code = policy_code
    monkeypatch.setattr(dashboard_service, "_run_dashboard_work", AsyncMock(side_effect=error))
    logger = MagicMock()
    monkeypatch.setattr(dashboard_service, "logger", logger)
    query = SimpleNamespace(
        name="sales",
        datasource="warehouse",
        model_path="models/shop.yml",
        use_model_snapshot=None,
        model_snapshot=None,
        parameter_names=lambda: set(),
    )
    meta = SimpleNamespace(slug="sales", datasource="warehouse", params=[], columns=[])
    result = await DashboardService(agent_config=_artifact_config())._run_metric_query(query, meta, {}, None, None)
    assert result.success is False
    assert result.errorCode == expected_code
    assert result.errorMessage == message
    if expected_code == "METRIC_QUERY_FAILED":
        logger.exception.assert_called_once()
    else:
        logger.exception.assert_not_called()


@pytest.mark.asyncio
async def test_dashboard_metric_tools_keep_explicit_request_policy_context(monkeypatch, tmp_path):
    from datus.tools import func_tool
    from datus.tools.func_tool import metric_artifact_tools, semantic_tools
    from datus.utils.exceptions import DatusException

    request_context = {"sql_policy": {"version": "request"}}
    config_context = {"sql_policy": {"version": "config"}}
    config = SimpleNamespace(project_root=str(tmp_path), policy_context=config_context)
    captured = []
    monkeypatch.setattr(func_tool, "DBFuncTool", lambda **_: object())
    monkeypatch.setattr(semantic_tools, "SemanticTools", lambda **kwargs: SimpleNamespace(**kwargs))

    def execute(query, *, semantic_tools, policy_context, **_):
        captured.append(semantic_tools.policy_context_provider())
        assert policy_context is request_context
        raise DatusException(ErrorCode.POLICY_DENIED, message="stop after checking the request boundary")

    monkeypatch.setattr(metric_artifact_tools, "execute_metric_artifact_query", execute)
    query = SimpleNamespace(
        name="sales",
        datasource="warehouse",
        model_path="models/shop.yml",
        use_model_snapshot=None,
        model_snapshot=None,
        parameter_names=lambda: set(),
    )
    meta = SimpleNamespace(slug="sales", datasource="warehouse", params=[], columns=[])
    result = await DashboardService(agent_config=config)._run_metric_query(query, meta, {}, None, request_context)
    assert result.errorCode == "POLICY_DENIED"
    assert captured == [request_context]
    assert config.policy_context is config_context


@pytest.mark.asyncio
@pytest.mark.parametrize("force_snapshot", [True, None])
async def test_metric_preview_uses_saved_model_with_destination_policy(monkeypatch, tmp_path, force_snapshot):
    from types import SimpleNamespace

    from datus.tools import func_tool
    from datus.tools.func_tool import metric_artifact_tools, semantic_tools
    from datus.utils.exceptions import DatusException

    config = SimpleNamespace(project_root=str(tmp_path))
    policy_context = {"sql_policy": {"version": "destination"}}
    query = SimpleNamespace(
        name="sales",
        datasource="destination",
        execution_context={"datasource": "destination"},
        model_path="subject/semantic_models/source/shop.yml",
        use_model_snapshot=force_snapshot,
        model_snapshot="saved model",
        model_snapshot_path="models/shop.yml",
        parameter_names=lambda: set(),
    )
    meta = SimpleNamespace(slug="sales", datasource="destination", params=[], columns=[])

    def build_semantic_tools(**kwargs):
        assert kwargs["runtime_db_context_provider"]() == query.execution_context
        return SimpleNamespace(runtime_connection_config=lambda: config)

    def execute(saved, *, policy_context, **_):
        assert saved is query
        assert policy_context == {"sql_policy": {"version": "destination"}}
        raise DatusException(ErrorCode.POLICY_DENIED, message="destination denies the query")

    monkeypatch.setattr(func_tool, "DBFuncTool", lambda **_: object())
    monkeypatch.setattr(semantic_tools, "SemanticTools", build_semantic_tools)
    monkeypatch.setattr(metric_artifact_tools, "execute_published_metric_query", execute)

    result = await DashboardService(agent_config=config)._run_metric_query(query, meta, {}, tmp_path, policy_context)
    assert result.errorCode == "POLICY_DENIED"


def _write_dashboard(
    project_files_root: Path,
    *,
    dashboard_slug: str = "demo",
    query_slug: str = "by_region",
    with_template: bool = True,
) -> Path:
    """Lay out a minimal on-disk dashboard fixture under
    ``<project_files_root>/dashboards/<slug>/``.

    Returns the dashboard directory.
    """
    dashboard_dir = project_files_root / "dashboards" / dashboard_slug
    (dashboard_dir / "render").mkdir(parents=True, exist_ok=True)
    (dashboard_dir / "render" / "app.jsx").write_text(_SAMPLE_APP_JSX, encoding="utf-8")
    (dashboard_dir / "manifest.json").write_text(json.dumps(_SAMPLE_MANIFEST), encoding="utf-8")
    if with_template:
        queries_dir = dashboard_dir / "queries"
        queries_dir.mkdir(parents=True, exist_ok=True)
        (queries_dir / f"{query_slug}.sql.j2").write_text(_SAMPLE_SQL_J2, encoding="utf-8")
        (queries_dir / f"{query_slug}.params.json").write_text(json.dumps(_SAMPLE_META), encoding="utf-8")
    return dashboard_dir


def _patch_executor(monkeypatch, *, captured: dict) -> None:
    """Replace the DB-execution suffix of ``run_query`` so tests focus on
    the template-source switch / render output, not the live connector path.

    The agent service late-imports ``datus.tools.func_tool`` at call time so
    monkeypatching ``DBFuncTool`` on the module attribute is safe.
    """

    class _FakeExecResult:
        success = True
        sql_return = [{"region": "APAC", "amount": 100}]

    class _FakeConnector:
        def execute_query(self, sql, result_format="list"):
            captured["sql"] = sql
            captured["result_format"] = result_format
            return _FakeExecResult()

    class _FakeDBFuncTool:
        def __init__(self, *, agent_config, sub_agent_name):
            captured["sub_agent_name"] = sub_agent_name

        def execution_context(self, connector, datasource):
            return {"datasource": datasource, "database": "live_database", "schema": "live_schema"}

        def connector_for_datasource_default(self, datasource):
            captured["datasource"] = datasource
            return _FakeConnector()

        def execute_read_enforced(self, sql, connector, *, datasource="", result_format="list", policy_context=None):
            captured["policy_context"] = policy_context
            return connector.execute_query(sql, result_format=result_format)

    import datus.tools.func_tool as func_tool_mod

    monkeypatch.setattr(func_tool_mod, "DBFuncTool", _FakeDBFuncTool)


# ---------------------------------------------------------------------------
# _load_local_template_pair
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_load_local_template_pair_reads_files_from_disk(tmp_path: Path):
    _write_dashboard(tmp_path)

    result = await _load_local_template_pair(tmp_path, "demo", "by_region")

    assert result.success is True
    sql_template, meta_text = result.data
    assert sql_template == _SAMPLE_SQL_J2
    assert json.loads(meta_text) == _SAMPLE_META


@pytest.mark.asyncio
async def test_load_local_template_pair_missing_returns_template_not_found(tmp_path: Path):
    _write_dashboard(tmp_path, with_template=False)

    result = await _load_local_template_pair(tmp_path, "demo", "missing")

    assert result.success is False
    assert result.errorCode == "TEMPLATE_NOT_FOUND"


@pytest.mark.asyncio
@pytest.mark.parametrize("metric_json, message", [("{", "Invalid JSON"), ("{}", "Field required")])
async def test_load_local_corrupt_metric_returns_template_corrupt(tmp_path, metric_json, message):
    dashboard = _write_dashboard(tmp_path)
    (dashboard / "queries/by_region.sql.j2").unlink()
    (dashboard / "queries/by_region.metric.json").write_text(metric_json, encoding="utf-8")
    result = await _load_local_template_pair(tmp_path, "demo", "by_region")
    assert result.success is False
    assert result.errorCode == "TEMPLATE_CORRUPT"
    assert message in result.errorMessage


@pytest.mark.asyncio
async def test_load_local_template_pair_rejects_invalid_dashboard_slug(tmp_path: Path):
    # Slug with traversal / invalid chars — fails the slug regex guard.
    result = await _load_local_template_pair(tmp_path, "../escape", "by_region")

    assert result.success is False
    assert result.errorCode == "INVALID_DASHBOARD_SLUG"


# ---------------------------------------------------------------------------
# DashboardService.get_detail
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_detail_returns_bundle_and_templates(tmp_path: Path):
    _write_dashboard(tmp_path)

    result = await DashboardService(agent_config=None).get_detail(
        project_files_root=tmp_path,
        dashboard_slug="demo",
    )

    assert result.success is True
    detail = result.data
    assert detail.slug == "demo"
    assert detail.name == "Demo Dashboard"
    assert detail.description == "Just a demo"

    # Flat files list includes the render entry and the queries pair —
    # manifest.json itself is intentionally absent (structured form lives
    # on ``manifest``).
    file_paths = {f.path for f in detail.files}
    assert "render/app.jsx" in file_paths
    assert "queries/by_region.sql.j2" in file_paths
    assert "queries/by_region.params.json" in file_paths
    assert "manifest.json" not in file_paths

    # The parsed templates sidecar carries the saved params/columns/datasource
    # so the outer-panel UI can drive filter affordances without re-parsing
    # the .params.json bytes from ``files``.
    assert len(detail.templates) == 1
    assert detail.templates[0].slug == "by_region"
    assert detail.templates[0].datasource == "warehouse"

    # Publication-side fields (subagent / dashboard_id / published_version /
    # published_at) are not part of the agent-side ``DashboardDetail``
    # schema — they live on Datus-backend's ``PublishedDashboardDetail``
    # subclass. The presence of any such attribute here would mean the
    # subclass leaked into agent code.
    assert not hasattr(detail, "subagent")
    assert not hasattr(detail, "dashboard_id")
    assert not hasattr(detail, "published_version")
    assert not hasattr(detail, "published_at")


@pytest.mark.asyncio
async def test_get_detail_batches_file_reads_into_constant_thread_dispatches(tmp_path: Path, monkeypatch):
    def build_dashboard(slug: str, extra_components: int, extra_queries: int) -> None:
        root = _write_dashboard(tmp_path, dashboard_slug=slug)
        for idx in range(extra_components):
            (root / "render" / f"widget_{idx}.jsx").write_text(f"export const W{idx} = () => null;\n", encoding="utf-8")
        for idx in range(extra_queries):
            qslug = f"metric_{idx}"
            (root / "queries" / f"{qslug}.sql.j2").write_text(_SAMPLE_SQL_J2, encoding="utf-8")
            (root / "queries" / f"{qslug}.params.json").write_text(
                json.dumps({**_SAMPLE_META, "slug": qslug}), encoding="utf-8"
            )

    build_dashboard("small_dash", extra_components=1, extra_queries=1)
    build_dashboard("large_dash", extra_components=12, extra_queries=6)

    dispatches = 0
    real_asyncio_to_thread = asyncio.to_thread
    real_anyio_run_sync = anyio.to_thread.run_sync

    async def counting_asyncio_to_thread(func, /, *args, **kwargs):
        nonlocal dispatches
        dispatches += 1
        return await real_asyncio_to_thread(func, *args, **kwargs)

    async def counting_anyio_run_sync(func, *args, **kwargs):
        nonlocal dispatches
        dispatches += 1
        return await real_anyio_run_sync(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", counting_asyncio_to_thread)
    monkeypatch.setattr(anyio.to_thread, "run_sync", counting_anyio_run_sync)

    service = DashboardService(agent_config=None)
    small = await service.get_detail(project_files_root=tmp_path, dashboard_slug="small_dash")
    small_dispatches = dispatches

    dispatches = 0
    large = await service.get_detail(project_files_root=tmp_path, dashboard_slug="large_dash")
    large_dispatches = dispatches

    assert small.success is True, small.errorMessage
    assert large.success is True, large.errorMessage
    assert len(small.data.templates) == 2
    assert len(large.data.templates) == 7
    assert (small_dispatches, large_dispatches) == (1, 1)


@pytest.mark.asyncio
async def test_get_detail_rejects_invalid_slug(tmp_path: Path):
    result = await DashboardService(agent_config=None).get_detail(
        project_files_root=tmp_path,
        dashboard_slug="../escape",
    )

    assert result.success is False
    assert result.errorCode == "INVALID_DASHBOARD_SLUG"


@pytest.mark.asyncio
async def test_get_detail_missing_dashboard_returns_not_found(tmp_path: Path):
    result = await DashboardService(agent_config=None).get_detail(
        project_files_root=tmp_path,
        dashboard_slug="never_existed",
    )

    assert result.success is False
    assert result.errorCode == "DASHBOARD_NOT_FOUND"


@pytest.mark.asyncio
async def test_get_detail_missing_manifest_returns_not_found(tmp_path: Path):
    """``render/app.jsx`` exists but ``manifest.json`` is missing — the
    bundle is unrenderable and must surface a deterministic error."""
    dashboard_dir = tmp_path / "dashboards" / "demo"
    (dashboard_dir / "render").mkdir(parents=True, exist_ok=True)
    (dashboard_dir / "render" / "app.jsx").write_text(_SAMPLE_APP_JSX, encoding="utf-8")

    result = await DashboardService(agent_config=None).get_detail(
        project_files_root=tmp_path,
        dashboard_slug="demo",
    )

    assert result.success is False
    assert result.errorCode == "DASHBOARD_NOT_FOUND"


# ---------------------------------------------------------------------------
# DashboardService.run_query — live-edit (no published_version)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_query_without_published_version_uses_local_template(monkeypatch, tmp_path: Path):
    """``published_version`` omitted → on-disk template feeds the render
    and the rendered SQL substitutes the supplied param.
    """
    _write_dashboard(tmp_path)
    captured: dict = {}
    _patch_executor(monkeypatch, captured=captured)

    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="by_region",
        params={"region": "APAC"},
        published_version=None,
    )

    assert result.success is True
    assert result.data.row_count == 1
    assert result.data.datasource == "warehouse"
    assert result.data.execution_context == {
        "datasource": "warehouse",
        "database": "live_database",
        "schema": "live_schema",
    }
    # The rendered SQL substitutes the param — confirms we read the
    # on-disk ``.sql.j2`` and ran it through ``render_dashboard_template``.
    assert "APAC" in captured["sql"]
    # The agent service hands the canonical sub-agent name to ``DBFuncTool``
    # so the connector picks the same datasource binding the LLM saved.
    assert captured["sub_agent_name"] == "gen_visual_dashboard"
    assert captured["datasource"] == "warehouse"


@pytest.mark.asyncio
async def test_run_query_forwards_request_policy_context_to_enforced_read(monkeypatch, tmp_path: Path):
    _write_dashboard(tmp_path)
    captured: dict = {}
    _patch_executor(monkeypatch, captured=captured)
    policy_context = {"row_filter": {"access_mode": "scoped", "store_ids": [1, 2]}}

    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="by_region",
        params={"region": "APAC"},
        policy_context=policy_context,
    )

    assert result.success is True
    assert captured["policy_context"] is policy_context


@pytest.mark.asyncio
async def test_run_query_rejects_invalid_query_slug(tmp_path: Path):
    """Defence-in-depth: the slug regex guard fires before any I/O so a
    crafted slug can't reach the filesystem walker."""
    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="../etc/passwd",
        params={},
    )

    assert result.success is False
    assert result.errorCode == "INVALID_QUERY_SLUG"


@pytest.mark.asyncio
async def test_run_query_rejects_non_dict_params(tmp_path: Path):
    """``params`` must be a JSON object so the param coercion step has
    something to walk."""
    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="by_region",
        params=["not", "a", "dict"],  # type: ignore[arg-type]
    )

    assert result.success is False
    assert result.errorCode == "INVALID_PARAMS"


# ---------------------------------------------------------------------------
# DashboardService.run_query — published_version branch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_query_published_version_without_loader_is_rejected(tmp_path: Path):
    """Agent-only deployments have no Postgres snapshot table; without an
    injected ``published_template_loader`` the published-version branch must
    refuse cleanly so callers don't silently fall through to the on-disk
    path with wrong semantics."""
    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="by_region",
        params={"region": "APAC"},
        published_version=1,
        published_template_loader=None,
    )

    assert result.success is False
    assert result.errorCode == "INVALID_PUBLISHED_VERSION"


@pytest.mark.asyncio
async def test_run_query_published_version_below_one_is_rejected(tmp_path: Path):
    """Even with a loader wired, a non-positive ``published_version`` must
    fail validation before calling out."""

    async def _never_called(_version):  # pragma: no cover - guards a defence
        raise AssertionError("loader should not be called when version is invalid")

    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="by_region",
        params={"region": "APAC"},
        published_version=0,
        published_template_loader=_never_called,
    )

    assert result.success is False
    assert result.errorCode == "INVALID_PUBLISHED_VERSION"


@pytest.mark.asyncio
async def test_run_query_published_version_uses_injected_loader(monkeypatch, tmp_path: Path):
    """When a loader is supplied, the on-disk tree is ignored — exercises
    the same seam the SaaS backend uses to feed
    ``visual_dashboard_versions`` snapshots into render+execute."""
    # Seed an on-disk dashboard with a sentinel SQL that would leak into
    # the rendered output if the on-disk path was hit by mistake.
    dashboard_dir = tmp_path / "dashboards" / "demo"
    (dashboard_dir / "queries").mkdir(parents=True, exist_ok=True)
    (dashboard_dir / "queries" / "by_region.sql.j2").write_text(
        "SELECT 'LOCAL_LEAKED' AS sentinel;\n", encoding="utf-8"
    )
    (dashboard_dir / "queries" / "by_region.params.json").write_text(json.dumps(_SAMPLE_META), encoding="utf-8")

    loader_calls: list = []

    async def _loader(version: int):
        from datus.api.models.base_models import Result

        loader_calls.append(version)
        return Result(success=True, data=(_SAMPLE_SQL_J2, json.dumps(_SAMPLE_META)))

    captured: dict = {}
    _patch_executor(monkeypatch, captured=captured)

    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="by_region",
        params={"region": "APAC"},
        published_version=2,
        published_template_loader=_loader,
    )

    assert result.success is True
    assert loader_calls == [2]
    # The on-disk sentinel must NOT appear — confirms the loader's output
    # won the source-selection.
    assert "LOCAL_LEAKED" not in captured["sql"]
    assert "APAC" in captured["sql"]


# ---------------------------------------------------------------------------
# _coerce_param_value — type coercion for one declared param
# ---------------------------------------------------------------------------


def _decl(name: str, type_: str, required: bool = True) -> TemplateParamDecl:
    return TemplateParamDecl(name=name, type=type_, required=required)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "type_, raw, expected",
    [
        ("string", "hello", "hello"),
        ("integer", 42, 42),
        ("integer", "-7", -7),
        ("number", 3.14, 3.14),
        ("number", 1, 1),
        ("number", "2.5", 2.5),
        ("boolean", True, True),
        ("boolean", False, False),
        ("date", "2026-05-28", "2026-05-28"),
    ],
)
def test_coerce_param_value_scalar_happy_paths(type_, raw, expected):
    assert _coerce_param_value(_decl("p", type_), raw) == expected


@pytest.mark.parametrize(
    "type_, raw",
    [
        ("string", 1),
        ("integer", True),  # bool must not pass as int
        ("integer", "abc"),
        ("number", True),
        ("number", "not-a-number"),
        ("number", object()),
        ("boolean", 1),
        ("date", "2026/05/28"),
        ("date", 20260528),
    ],
)
def test_coerce_param_value_scalar_rejects_bad_types(type_, raw):
    with pytest.raises(ValueError):
        _coerce_param_value(_decl("p", type_), raw)


def test_coerce_param_value_array_coerces_each_element():
    coerced = _coerce_param_value(_decl("ids", "integer[]"), ["1", 2, "3"])
    assert coerced == [1, 2, 3]


def test_coerce_param_value_array_rejects_non_list():
    with pytest.raises(ValueError, match="expected array"):
        _coerce_param_value(_decl("ids", "integer[]"), "1,2,3")


# ---------------------------------------------------------------------------
# _validate_params — full request payload against the declared params
# ---------------------------------------------------------------------------


def test_validate_params_returns_coerced_copy():
    decls = [_decl("region", "string"), _decl("count", "integer")]
    coerced = _validate_params(decls, {"region": "APAC", "count": "10"})
    assert coerced == {"region": "APAC", "count": 10}


def test_validate_params_rejects_unknown_param():
    with pytest.raises(ValueError, match="unknown params"):
        _validate_params([_decl("region", "string")], {"region": "APAC", "ghost": 1})


def test_validate_params_rejects_missing_required():
    decls = [_decl("region", "string"), _decl("count", "integer")]
    with pytest.raises(ValueError, match="missing required params"):
        _validate_params(decls, {"region": "APAC"})


def test_validate_params_required_null_rejected():
    """Supplying a required param explicitly as null must fail before render."""
    decls = [_decl("region", "string", required=True)]
    with pytest.raises(ValueError, match="missing required params"):
        _validate_params(decls, {"region": None})


def test_validate_params_optional_null_is_dropped():
    """Optional + None passes coercion (caller may render the absence-of-value
    branch of the Jinja template)."""
    decls = [_decl("region", "string", required=False)]
    coerced = _validate_params(decls, {"region": None})
    assert coerced == {}


def test_validate_params_wraps_per_param_coercion_error():
    """Per-param coercion failures bubble up with the param name attached so
    the wire error tells the client which filter to fix."""
    decls = [_decl("count", "integer")]
    with pytest.raises(ValueError, match="param 'count'"):
        _validate_params(decls, {"count": "not-a-number"})


# ---------------------------------------------------------------------------
# run_query — error branches around template / params / execution
# ---------------------------------------------------------------------------


def _patch_failing_executor(monkeypatch, *, exc: Exception | None = None, exec_result=None) -> None:
    """Override the DB layer with one that either raises during execute or
    returns a controllable result envelope. Mirrors ``_patch_executor`` but
    aims at the failure branches.
    """

    class _Connector:
        def execute_query(self, sql, result_format="list"):
            if exc is not None:
                raise exc
            return exec_result

    class _FakeDBFuncTool:
        def __init__(self, *, agent_config, sub_agent_name):
            self.agent_config = agent_config

        def execution_context(self, connector, datasource):
            return {"datasource": datasource, "database": "live_database", "schema": "live_schema"}

        def connector_for_datasource_default(self, datasource):
            return _Connector()

        def execute_read_enforced(self, sql, connector, *, datasource="", result_format="list", policy_context=None):
            return connector.execute_query(sql, result_format=result_format)

    import datus.tools.func_tool as func_tool_mod

    monkeypatch.setattr(func_tool_mod, "DBFuncTool", _FakeDBFuncTool)


@pytest.mark.asyncio
async def test_run_query_template_corrupt_returns_template_corrupt(tmp_path: Path):
    """``.params.json`` that's not valid JSON → TEMPLATE_CORRUPT (not silently
    swallowed). Caller can surface the parse error to the UI."""
    dashboard_dir = tmp_path / "dashboards" / "demo"
    queries = dashboard_dir / "queries"
    queries.mkdir(parents=True)
    (queries / "q.sql.j2").write_text("SELECT 1\n", encoding="utf-8")
    (queries / "q.params.json").write_text("{not-json", encoding="utf-8")

    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="q",
        params={},
    )

    assert result.success is False
    assert result.errorCode == "TEMPLATE_CORRUPT"


@pytest.mark.asyncio
async def test_run_query_invalid_param_value_returns_invalid_params(tmp_path: Path):
    """A param value the declared type can't coerce → INVALID_PARAMS, not
    a downstream render or execution error."""
    _write_dashboard(tmp_path)

    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="by_region",
        params={"region": 42},  # declared as string
    )

    assert result.success is False
    assert result.errorCode == "INVALID_PARAMS"


@pytest.mark.asyncio
async def test_run_query_render_error_returns_template_render_error(tmp_path: Path, monkeypatch):
    """A Jinja2 render failure surfaces TEMPLATE_RENDER_ERROR — not a
    QUERY_EXECUTION_FAILED — so callers know the template, not the data,
    is the problem."""
    _write_dashboard(tmp_path)

    import datus.api.services.dashboard_service as service_mod

    def _boom(sql_template, decls, params):
        raise ValueError("synthetic render failure")

    monkeypatch.setattr(service_mod, "render_dashboard_template", _boom)

    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="by_region",
        params={"region": "APAC"},
    )

    assert result.success is False
    assert result.errorCode == "TEMPLATE_RENDER_ERROR"


@pytest.mark.asyncio
async def test_run_query_datasource_resolution_failure_returns_datasource_unavailable(tmp_path: Path, monkeypatch):
    """``DBFuncTool._get_connector`` raising → DATASOURCE_UNAVAILABLE.
    Distinct error code so the UI can prompt the user to fix the binding
    rather than retry the query."""
    _write_dashboard(tmp_path)

    class _Broken:
        def __init__(self, *, agent_config, sub_agent_name):
            pass

        def execution_context(self, connector, datasource):
            return {"datasource": datasource, "database": "live_database", "schema": "live_schema"}

        def connector_for_datasource_default(self, datasource):
            raise RuntimeError(f"no datasource named {datasource!r}")

    import datus.tools.func_tool as func_tool_mod

    monkeypatch.setattr(func_tool_mod, "DBFuncTool", _Broken)

    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="by_region",
        params={"region": "APAC"},
    )

    assert result.success is False
    assert result.errorCode == "DATASOURCE_UNAVAILABLE"


@pytest.mark.asyncio
@pytest.mark.parametrize("metric", [False, True], ids=["sql", "metric"])
async def test_dashboard_returns_datasource_busy_for_duckdb_lock(tmp_path, monkeypatch, metric):
    from datus.tools import func_tool

    db_path = tmp_path / "warehouse.duckdb"
    connector = DuckdbConnector(DuckDBConfig(db_path=str(db_path)))
    driver_error = duckdb.IOException(
        f'IO Error: Could not set lock on file "{db_path}": Conflicting lock is held in PID 0.'
    )
    original_connect = duckdb.connect

    def connect(path, **kwargs):
        if path == str(db_path):
            raise driver_error
        return original_connect(path, **kwargs)

    monkeypatch.setattr(duckdb, "connect", connect)
    monkeypatch.setattr(func_tool, "DBFuncTool", lambda **_: connector.connect())
    service = DashboardService(agent_config=_artifact_config())

    if metric:
        query = SimpleNamespace(name="sales", datasource="warehouse", parameter_names=set)
        meta = SimpleNamespace(slug="sales", datasource="warehouse", params=[], columns=[])
        result = await service._run_metric_query(query, meta, {}, tmp_path, None)
    else:
        _write_dashboard(tmp_path)
        result = await service.run_query(
            project_files_root=tmp_path,
            dashboard_slug="demo",
            query_slug="by_region",
            params={"region": "APAC"},
        )

    assert result.success is False
    assert result.errorCode == "DATASOURCE_BUSY"
    assert str(db_path) not in result.errorMessage


@pytest.mark.asyncio
async def test_run_query_connector_raises_returns_query_execution_failed(tmp_path: Path, monkeypatch):
    _write_dashboard(tmp_path)
    _patch_failing_executor(monkeypatch, exc=RuntimeError("connection lost"))

    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="by_region",
        params={"region": "APAC"},
    )

    assert result.success is False
    assert result.errorCode == "QUERY_EXECUTION_FAILED"


@pytest.mark.asyncio
async def test_run_query_connector_returns_unsuccessful_envelope(tmp_path: Path, monkeypatch):
    """``execute_query`` returns ``success=False`` (e.g. SQL error caught by
    the connector) → QUERY_EXECUTION_FAILED."""
    _write_dashboard(tmp_path)

    class _Bad:
        success = False
        error = "syntax error near 'SELEC'"

    _patch_failing_executor(monkeypatch, exec_result=_Bad())

    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="by_region",
        params={"region": "APAC"},
    )

    assert result.success is False
    assert result.errorCode == "QUERY_EXECUTION_FAILED"
    assert "syntax error" in (result.errorMessage or "")


@pytest.mark.asyncio
async def test_run_query_reports_a_policy_refusal_as_its_own_code(tmp_path: Path, monkeypatch):
    """A refusal is not a failed query, and the viewer renders it differently.

    Folded into QUERY_EXECUTION_FAILED it arrived as
    ``query failed: error_code=400002, error_message=<the only useful part>``,
    which a dashboard then repeated once per panel under a retry button that
    could not help.
    """
    _write_dashboard(tmp_path)

    class _Denied:
        success = False
        error = "you have no value for store_id, which this project's row policies filter by."
        error_code = ErrorCode.POLICY_DENIED.code

    _patch_failing_executor(monkeypatch, exec_result=_Denied())

    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="by_region",
        params={"region": "APAC"},
    )

    assert result.success is False
    assert result.errorCode == "POLICY_DENIED"
    # Verbatim: no "query failed:" in front of a sentence already written for
    # whoever is reading it.
    assert result.errorMessage == _Denied.error


@pytest.mark.asyncio
async def test_run_query_rejects_non_list_sql_return(tmp_path: Path, monkeypatch):
    """A connector that returns ``sql_return`` as something other than a list
    means the protocol is broken — fail hard, don't try to recover."""
    _write_dashboard(tmp_path)

    class _Bad:
        success = True
        sql_return = {"rows": []}  # not a list

    _patch_failing_executor(monkeypatch, exec_result=_Bad())

    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="by_region",
        params={"region": "APAC"},
    )

    assert result.success is False
    assert result.errorCode == "QUERY_EXECUTION_FAILED"


@pytest.mark.asyncio
async def test_run_query_rejects_non_dict_row(tmp_path: Path, monkeypatch):
    """Each row must be a dict (column→value); rejecting positional lists
    keeps the wire schema unambiguous."""
    _write_dashboard(tmp_path)

    class _Bad:
        success = True
        sql_return = [["APAC", 100]]  # positional, not dict — must fail

    _patch_failing_executor(monkeypatch, exec_result=_Bad())

    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path,
        dashboard_slug="demo",
        query_slug="by_region",
        params={"region": "APAC"},
    )

    assert result.success is False
    assert result.errorCode == "QUERY_EXECUTION_FAILED"


# ---------------------------------------------------------------------------
# get_detail — corruption + bundle-shape error branches
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_detail_corrupt_manifest_returns_not_found(tmp_path: Path):
    """``manifest.json`` exists but isn't valid JSON / schema → callers see
    DASHBOARD_NOT_FOUND with a parse-error reason rather than crashing the
    request."""
    dashboard_dir = tmp_path / "dashboards" / "demo"
    (dashboard_dir / "render").mkdir(parents=True)
    (dashboard_dir / "render" / "app.jsx").write_text(_SAMPLE_APP_JSX, encoding="utf-8")
    (dashboard_dir / "manifest.json").write_text("{not-json", encoding="utf-8")

    result = await DashboardService(agent_config=None).get_detail(
        project_files_root=tmp_path,
        dashboard_slug="demo",
    )

    assert result.success is False
    assert result.errorCode == "DASHBOARD_NOT_FOUND"
    assert "corrupt" in (result.errorMessage or "").lower()


@pytest.mark.asyncio
async def test_get_detail_skips_malformed_template_meta(tmp_path: Path):
    """A junk ``.params.json`` sibling must not abort the detail call — it
    just drops out of the parsed ``templates`` list (the file itself still
    surfaces in ``files`` so the IDE can show the parse error)."""
    dashboard_dir = _write_dashboard(tmp_path)
    bad_meta = dashboard_dir / "queries" / "broken.params.json"
    bad_meta.write_text("{not-json", encoding="utf-8")
    # The sibling .sql.j2 keeps the pair shape consistent with what the
    # walker would normally see; the walker still surfaces the file in
    # ``files`` even though the meta parse fails.
    (dashboard_dir / "queries" / "broken.sql.j2").write_text("SELECT 1\n", encoding="utf-8")

    result = await DashboardService(agent_config=None).get_detail(
        project_files_root=tmp_path,
        dashboard_slug="demo",
    )

    assert result.success is True
    template_slugs = [t.slug for t in result.data.templates]
    assert "broken" not in template_slugs
    assert "by_region" in template_slugs


@pytest.mark.asyncio
@pytest.mark.parametrize("saved_context", [None, {"datasource": "warehouse", "database": "selected"}])
async def test_sql_dashboard_legacy_default_and_saved_context_use_the_actual_database(
    tmp_path, monkeypatch, saved_context
):
    import sqlite3
    from collections import OrderedDict

    from datus.configuration.agent_config import DbConfig
    from datus.tools import func_tool
    from datus.tools.db_tools.db_manager import DBManager
    from datus.tools.func_tool.database import DBFuncTool

    for name, amount in [("configured", 25), ("selected", 999)]:
        with sqlite3.connect(tmp_path / f"{name}.sqlite") as connection:
            connection.execute("CREATE TABLE sales(region TEXT, amount INTEGER)")
            connection.execute("INSERT INTO sales VALUES ('APAC', ?)", (amount,))
    manager = DBManager(
        {"warehouse": DbConfig(type="sqlite", path_pattern=str(tmp_path / "*.sqlite"), database="configured")}
    )
    tool = object.__new__(DBFuncTool)
    tool._db_manager = manager
    tool._default_datasource = "warehouse"
    tool._default_database = "selected"
    tool._runtime_db_context = {"datasource": "warehouse", "database": "selected"}
    tool._execution_context_connectors = OrderedDict()
    # Route through the real connectors; SQL policy enforcement has separate coverage.
    tool.execute_read_enforced = lambda sql, connector, **kwargs: connector.execute_query(sql, result_format="list")
    monkeypatch.setattr(func_tool, "DBFuncTool", lambda **kwargs: tool)
    dashboard = _write_dashboard(tmp_path)
    meta = {**_SAMPLE_META, "execution_context": saved_context}
    (dashboard / "queries/by_region.params.json").write_text(json.dumps(meta))
    try:
        result = await DashboardService(agent_config=_artifact_config()).run_query(
            project_files_root=tmp_path, dashboard_slug="demo", query_slug="by_region", params={"region": "APAC"}
        )
        assert result.success is True, result.errorMessage
        assert result.data.rows == [{"region": "APAC", "amount": 25 if saved_context is None else 999}]
        assert result.data.execution_context["database"] == ("configured" if saved_context is None else "selected")
    finally:
        tool.close()
        manager.close()


@pytest.mark.asyncio
async def test_cached_dashboard_connector_reports_busy_when_reopening(tmp_path, monkeypatch):
    _write_dashboard(tmp_path)
    path = str(tmp_path / "shared.duckdb")
    connector = DuckdbConnector(DuckDBConfig(db_path=path, close_after_use=True))
    connector.connect()

    def busy(*args, **kwargs):
        raise duckdb.IOException(f'IO Error: Could not set lock on file "{path}": Conflicting lock is held in PID 42.')

    monkeypatch.setattr(duckdb, "connect", busy)
    failed = connector.execute_query("SELECT 1", "list")
    _patch_failing_executor(monkeypatch, exec_result=failed)
    result = await DashboardService(agent_config=_artifact_config()).run_query(
        project_files_root=tmp_path, dashboard_slug="demo", query_slug="by_region", params={"region": "APAC"}
    )
    assert not result.success
    assert result.errorCode == "DATASOURCE_BUSY"
    assert path not in result.errorMessage


# ---------------------------------------------------------------------------
# #1829 — DashboardService.run_query deterministic lease cleanup & shutdown
# ---------------------------------------------------------------------------


def _real_sqlite_dashboard_config(tmp_path: Path, monkeypatch):
    """Build a real AgentConfig + isolated SQLite DBManager and track created DBFuncTools."""
    import sqlite3

    from datus.configuration.agent_config import AgentConfig, DbConfig
    from datus.tools.db_tools.db_manager import DBManager
    from datus.tools.func_tool import database as database_mod

    for name, rows in [
        ("configured", [("APAC", 25), ("EMEA", 40)]),
        ("selected", [("APAC", 999), ("EMEA", 500)]),
    ]:
        with sqlite3.connect(tmp_path / f"{name}.sqlite") as connection:
            connection.execute("CREATE TABLE sales(region TEXT, amount INTEGER)")
            connection.executemany("INSERT INTO sales VALUES (?, ?)", rows)

    db_configs = {
        "warehouse": DbConfig(
            type="sqlite",
            path_pattern=str(tmp_path / "*.sqlite"),
            database="configured",
        )
    }
    manager = DBManager(db_configs)
    config = AgentConfig(
        nodes={},
        project_root=str(tmp_path),
        home=str(tmp_path / "datus_home"),
    )
    config.services.datasources = db_configs
    config.current_datasource = "warehouse"
    created_tools: list = []
    real_init = database_mod.DBFuncTool.__init__

    def tracking_init(self, *args, **kwargs):
        created_tools.append(self)
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(database_mod, "db_manager_instance", lambda _cfgs: manager)
    monkeypatch.setattr(database_mod, "SchemaWithValueRAG", lambda *_: None)
    monkeypatch.setattr(database_mod.DBFuncTool, "__init__", tracking_init)
    return config, manager, created_tools


@pytest.mark.asyncio
@pytest.mark.parametrize("saved_context", [None, {"datasource": "warehouse", "database": "selected"}])
async def test_run_query_releases_leases_and_unblocks_manager_close_without_gc(
    tmp_path: Path, monkeypatch, saved_context
):
    import asyncio
    import threading

    config, manager, created_tools = _real_sqlite_dashboard_config(tmp_path, monkeypatch)
    dashboard = _write_dashboard(tmp_path)
    (dashboard / "queries" / "by_region.sql.j2").write_text(
        "-- @datus-params region:string\nSELECT SUM(amount) AS total FROM sales WHERE region = :region\n",
        encoding="utf-8",
    )
    (dashboard / "queries" / "by_region.params.json").write_text(
        json.dumps(
            {
                **_SAMPLE_META,
                "columns": [{"name": "total", "type": "number"}],
                "execution_context": saved_context,
            }
        ),
        encoding="utf-8",
    )
    service = DashboardService(agent_config=config)

    try:
        for region in ("APAC", "EMEA", "APAC", "EMEA"):
            result = await service.run_query(
                project_files_root=tmp_path,
                dashboard_slug="demo",
                query_slug="by_region",
                params={"region": region},
            )
            assert result.success is True, result.errorMessage
            expected = (25 if region == "APAC" else 40) if saved_context is None else (999 if region == "APAC" else 500)
            assert result.data.rows == [{"total": expected}]

        # Keep strong references to every constructed DBFuncTool so refcounting
        # and cyclic GC cannot hide a missing explicit close().
        assert len(created_tools) == 4
        assert manager._leases == {}

        close_done = threading.Event()

        def close_pool():
            manager.close()
            close_done.set()

        closer = threading.Thread(target=close_pool, daemon=True)
        closer.start()
        assert await asyncio.to_thread(close_done.wait, 2.0), (
            "manager.close() blocked waiting for retained dashboard leases"
        )
        closer.join(timeout=2.0)
        assert not closer.is_alive()
    finally:
        for tool in created_tools:
            tool.close()
        manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expected_code",
    ["DATASOURCE_UNAVAILABLE", "QUERY_EXECUTION_FAILED", "METRIC_QUERY_FAILED"],
    ids=["resolution", "sql", "metric"],
)
async def test_run_query_releases_leases_on_error(tmp_path: Path, monkeypatch, expected_code: str):
    config, manager, created_tools = _real_sqlite_dashboard_config(tmp_path, monkeypatch)
    service = DashboardService(agent_config=config)

    try:
        if expected_code == "METRIC_QUERY_FAILED":
            query = SimpleNamespace(
                name="sales_metric",
                datasource="warehouse",
                model_path="../escape.yml",
                use_model_snapshot=False,
                model_snapshot=None,
                execution_context={"datasource": "warehouse", "database": "configured"},
                parameter_names=lambda: set(),
            )
            meta = SimpleNamespace(slug="sales_metric", datasource="warehouse", params=[])
            result = await service._run_metric_query(query, meta, {}, tmp_path, None)
        else:
            dashboard = _write_dashboard(tmp_path)
            if expected_code == "DATASOURCE_UNAVAILABLE":
                database = "no_such_db"
            else:
                database = "selected"
                (dashboard / "queries" / "by_region.sql.j2").write_text(
                    "SELECT * FROM missing_sales WHERE region = :region\n", encoding="utf-8"
                )
            meta = {**_SAMPLE_META, "execution_context": {"datasource": "warehouse", "database": database}}
            (dashboard / "queries" / "by_region.params.json").write_text(json.dumps(meta), encoding="utf-8")
            result = await service.run_query(
                project_files_root=tmp_path,
                dashboard_slug="demo",
                query_slug="by_region",
                params={"region": "APAC"},
            )

        assert result.success is False
        assert result.errorCode == expected_code
        assert len(created_tools) == 1
        assert manager._leases == {}
    finally:
        for tool in created_tools:
            tool.close()
        manager.close()


@pytest.mark.asyncio
async def test_run_query_cancellation_keeps_lease_until_sql_worker_exits_then_unblocks_close(
    tmp_path: Path, monkeypatch
):
    import asyncio
    import threading

    config, manager, created_tools = _real_sqlite_dashboard_config(tmp_path, monkeypatch)
    cancel_dash = _write_dashboard(tmp_path)
    (cancel_dash / "queries" / "by_region.sql.j2").write_text(
        "SELECT hold_query() AS blocked, SUM(amount) AS total FROM sales WHERE region = :region\n",
        encoding="utf-8",
    )
    (cancel_dash / "queries" / "by_region.params.json").write_text(
        json.dumps(
            {
                **_SAMPLE_META,
                "columns": [{"name": "blocked", "type": "number"}, {"name": "total", "type": "number"}],
                "execution_context": {"datasource": "warehouse", "database": "selected"},
            }
        ),
        encoding="utf-8",
    )

    entered = threading.Event()
    release = threading.Event()
    exited = threading.Event()

    def hold_query():
        entered.set()
        try:
            release.wait(timeout=5.0)
            return 1
        finally:
            exited.set()

    # Pre-register the blocking UDF on the exact SQLite connector that the saved execution_context borrows.
    from datus.schemas.database_context import DatabaseExecutionContext

    saved_coords = DatabaseExecutionContext.from_mapping({"datasource": "warehouse", "database": "selected"})
    selected_lease_key = ("warehouse", ("selected", "", ""))
    with manager.acquire_conn("warehouse", "selected", context=saved_coords) as conn:
        conn.connect()
        conn.connection.create_function("hold_query", 0, hold_query)

    close_waiting = threading.Event()
    close_done = threading.Event()
    leases_seen_by_closer: list[set[tuple]] = []
    original_wait = manager._condition.wait

    def observing_wait(*args, **kwargs):
        leases_seen_by_closer.append(set(manager._leases))
        close_waiting.set()
        return original_wait(*args, **kwargs)

    monkeypatch.setattr(manager._condition, "wait", observing_wait)

    service = DashboardService(agent_config=config)
    task = asyncio.create_task(
        service.run_query(
            project_files_root=tmp_path,
            dashboard_slug="demo",
            query_slug="by_region",
            params={"region": "APAC"},
        )
    )
    closer = threading.Thread(target=lambda: (manager.close(), close_done.set()), daemon=True)

    try:
        assert await asyncio.to_thread(entered.wait, 5.0), "SQL worker did not enter blocking UDF"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # While the SQL worker is still blocked inside hold_query(), the lease must remain held
        # and manager.close() must wait on active leases rather than closing under the worker.
        assert not exited.is_set()
        assert selected_lease_key in manager._leases
        closer.start()
        assert await asyncio.to_thread(close_waiting.wait, 5.0), "manager.close() did not wait for active SQL lease"
        assert selected_lease_key in leases_seen_by_closer[0]
        assert not close_done.is_set()

        # Once the SQL worker finishes, the worker's finally block releases the lease and unblocks close().
        release.set()
        assert await asyncio.to_thread(exited.wait, 5.0)
        assert await asyncio.to_thread(close_done.wait, 2.0), "manager.close() stayed blocked after SQL worker exited"
        closer.join(timeout=2.0)
        assert not closer.is_alive()
        assert len(created_tools) == 1
        assert manager._leases == {}
    finally:
        release.set()
        await asyncio.to_thread(exited.wait, 5.0)
        for tool in created_tools:
            tool.close()
        manager.close()


@pytest.mark.asyncio
async def test_dashboard_sql_does_not_block_interactive_workers(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import ContextVar
    from threading import Event

    from datus.tools import func_tool

    _write_dashboard(tmp_path)
    _patch_executor(monkeypatch, captured={})
    loop = asyncio.get_running_loop()
    marker = ContextVar("caller")
    marker.set("dashboard-user")
    started = asyncio.Event()
    release = Event()
    seen = []
    original = func_tool.DBFuncTool.execute_read_enforced

    def slow(*args, **kwargs):
        seen.append(marker.get())
        loop.call_soon_threadsafe(started.set)
        release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(func_tool.DBFuncTool, "execute_read_enforced", slow)
    loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
    task = asyncio.create_task(
        DashboardService(_artifact_config()).run_query(
            project_files_root=tmp_path, dashboard_slug="demo", query_slug="by_region", params={"region": "APAC"}
        )
    )
    try:
        await asyncio.wait_for(started.wait(), 3)
        assert await asyncio.wait_for(asyncio.to_thread(lambda: "interactive"), 1) == "interactive"
        assert not task.done()
    finally:
        release.set()
        result = await task
    assert result.success and result.data.row_count == 1
    assert seen == ["dashboard-user"]


@pytest.mark.asyncio
async def test_cancelled_dashboard_query_retains_capacity_until_driver_finishes(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import BoundedSemaphore, Event

    from datus.api.services import dashboard_service as module

    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = Event()

    def driver():
        loop.call_soon_threadsafe(started.set)
        release.wait(5)

    monkeypatch.setattr(module, "_QUERY_SLOTS", BoundedSemaphore(1))
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(module, "_QUERY_POOL", pool)
        task = asyncio.create_task(module._run_dashboard_work(driver))
        try:
            await asyncio.wait_for(started.wait(), 3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(module._DashboardBusy, match="capacity"):
                await module._run_dashboard_work(lambda: "unexpected")
        finally:
            release.set()
        await loop.run_in_executor(pool, lambda: None)
        assert await module._run_dashboard_work(lambda: "recovered") == "recovered"


@pytest.mark.asyncio
async def test_dashboard_saturation_returns_busy_before_opening_tool(monkeypatch, tmp_path):
    from threading import BoundedSemaphore

    from datus.api.services import dashboard_service as module

    _write_dashboard(tmp_path)
    monkeypatch.setattr(module, "_QUERY_SLOTS", BoundedSemaphore(0))
    service = DashboardService(_artifact_config())
    result = await service.run_query(
        project_files_root=tmp_path, dashboard_slug="demo", query_slug="by_region", params={"region": "APAC"}
    )
    assert not result.success and result.errorCode == "DATASOURCE_BUSY"
    assert "capacity" in result.errorMessage


@pytest.mark.asyncio
async def test_cancelled_queued_queries_keep_their_slots_until_dequeued(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import BoundedSemaphore, Event

    from datus.api.services import dashboard_service as module

    loop = asyncio.get_running_loop()
    release = Event()
    calls = []
    monkeypatch.setattr(module, "_QUERY_SLOTS", BoundedSemaphore(2))
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(module, "_QUERY_POOL", pool)
        blocker = pool.submit(release.wait, 5)
        try:
            for _ in range(2):
                queued = asyncio.create_task(module._run_dashboard_work(lambda: calls.append("cancelled")))
                await asyncio.sleep(0)
                queued.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await queued
            for _ in range(32):
                with pytest.raises(module._DashboardBusy):
                    await asyncio.wait_for(module._run_dashboard_work(lambda: calls.append("overflow")), 1)
        finally:
            release.set()
        await asyncio.wrap_future(blocker)
        await loop.run_in_executor(pool, lambda: None)
        assert not calls
        assert await module._run_dashboard_work(lambda: "ready") == "ready"
