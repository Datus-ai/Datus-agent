# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Metric input predicates and saved queries against the real Dosi binding."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import duckdb
import pytest
import yaml

from datus.configuration.agent_config import AgentConfig, NodeConfig
from datus.tools.func_tool import DBFuncTool, ReportArtifactTools
from datus.tools.func_tool.base import FuncToolResult
from datus.tools.func_tool.semantic_tools import SemanticTools

pytestmark = [pytest.mark.acceptance, pytest.mark.nightly]

FIXTURE_DIR = Path(__file__).parents[2] / "data" / "semantic_models" / "window_filters"
MODEL_PATH = FIXTURE_DIR / "model.yaml"
SEED_PATH = FIXTURE_DIR / "seed.sql"

PRODUCT_ITEM = ["scores.product", "scores.item"]
RANKING = ["item_rank", "items_in_product"]


@pytest.fixture
def query_tool(tmp_path, monkeypatch) -> SemanticTools:
    database = tmp_path / "window_filters.duckdb"
    with duckdb.connect(str(database)) as connection:
        connection.execute(SEED_PATH.read_text(encoding="utf-8"))

    config = AgentConfig(
        nodes={"semantic": NodeConfig(model="mock", input=None)},
        home=str(tmp_path / "home"),
        project_name="dosi_query_filters_acceptance",
        project_root=str(tmp_path / "workspace"),
        target="mock",
        models={
            "mock": {
                "type": "openai",
                "api_key": "unused",
                "model": "unused",
                "base_url": "http://127.0.0.1:1",
            }
        },
        services={
            "datasources": {
                "window_filters": {
                    "type": "duckdb",
                    "uri": str(database),
                    "default": True,
                }
            },
        },
    )
    config.current_datasource = "window_filters"
    model_dir = Path(config.project_root) / "subject" / "semantic_models" / "window_filters"
    model_dir.mkdir(parents=True)
    (model_dir / "model.yaml").write_text(MODEL_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(config.path_manager, "semantic_model_path", lambda datasource: model_dir)

    # Metric queries do not use MetricRAG. Replacing that unrelated storage
    # dependency keeps this suite on the real engine binding, SQL execution,
    # and the Agent tool contract.
    with patch("datus.tools.func_tool.semantic_tools.MetricRAG"):
        tool = SemanticTools(agent_config=config)

    assert type(tool.runtime).__module__ == "datus.tools.semantic_tools.dosi.runtime"
    return tool


def _rows(result) -> list[dict]:
    assert result.success == 1, result.error
    return result.result["data"]


def _by_item(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(row["product"], row["item"]): row for row in rows}


@pytest.mark.parametrize(
    "dimension,grain,mapping",
    [
        ("metric_time", None, "metric_time"),
        ("metric_time", "month", "metric_time"),
        ("scores.day", None, "scores.day"),
        ("scores.day", "month", "scores.day"),
        ("scores.day", "month", "day__month"),
    ],
)
def test_business_verification_normalizes_native_time_dimensions(query_tool, dimension, grain, mapping):
    """A filtered native group and its structured host query agree on the period and total."""
    from dataclasses import asdict

    from datus.tools.func_tool.generation_evidence import GenerationEvidence

    evidence = GenerationEvidence()
    query_tool.generation_evidence = evidence
    predicate = "scores.day = DATE '2025-06-02'"
    field = mapping.split(".")[-1]
    column = f"{field}__{grain}" if grain and "__" not in field else field
    group = f"DATE_TRUNC('{grain}', {dimension}) AS {column}" if grain else dimension
    answer = query_tool.engine_tools().call(
        "query_metrics", {"metrics": ["score_total"], "group_by": [group], "where_sql": predicate}
    )
    assert answer.success == 1, answer.error
    period = "2025-06-01" if grain else "2025-06-02"
    assert answer.result.splitlines() == ["rows: 1", "", f"{column},score_total", f"{period},25.0"]

    rows = _rows(
        query_tool.query_metrics(
            metrics=["score_total"], dimensions=[dimension], time_granularity=grain, where=predicate
        )
    )
    assert rows == [{column: period, "score_total": 25.0}]
    # An exploratory query must not produce delivery evidence.
    assert "business_validation" not in asdict(evidence)
    assert evidence == GenerationEvidence()


def test_sql_null_predicate_filters_all_groups(query_tool):
    assert _rows(query_tool.query_metrics(metrics=RANKING, dimensions=PRODUCT_ITEM, where="  "))
    assert _rows(query_tool.query_metrics(metrics=RANKING, dimensions=PRODUCT_ITEM, where="NULL")) == []


def test_where_on_a_grouping_dimension_scopes_window_population(query_tool):
    unfiltered = _by_item(_rows(query_tool.query_metrics(metrics=RANKING, dimensions=PRODUCT_ITEM)))
    selected = [("p1", "b"), ("p2", "i")]
    assert [unfiltered[key]["item_rank"] for key in selected] == [3, 2]
    result = query_tool.query_metrics(metrics=RANKING, dimensions=PRODUCT_ITEM, where="scores.item IN ('b', 'i')")
    rows = _by_item(_rows(result))
    assert set(rows) == set(selected)
    assert all((row["item_rank"], row["items_in_product"]) == (1, 1) for row in rows.values())


@pytest.mark.parametrize(
    "where", ["score_total > 20", "item_rank > 1", "scores.score > 5 AND (score_total >= 9 OR score_total = 5)"]
)
def test_metric_in_where_returns_structured_validation_error(query_tool, where):
    result = query_tool.query_metrics(metrics=["score_total"], dimensions=PRODUCT_ITEM, where=where)
    assert result.success == 0
    assert result.result["code"] == "metric_in_where"
    assert "before" in result.error


def test_metric_artifact_uses_real_engine_and_enforced_connector(query_tool, monkeypatch):
    """A saved grouped metric agrees with native execution, including filters."""
    import json

    ref = {"path": [], "name": "score_total"}
    tools = ReportArtifactTools(
        agent_config=query_tool.agent_config,
        db_func_tool=DBFuncTool(agent_config=query_tool.agent_config),
        semantic_tools=query_tool,
    )
    assert tools.start_new_report("metric_engine", "Scores", "Native metric integration").success == 1

    def assert_rejected(metric, diagnostic):
        result = tools.save_metric_query(
            name="scores", query={"metric": metric}, goal="Scores by item", hypothesis="Only selected items appear"
        )
        assert result.success == 0
        assert diagnostic in result.error
        assert list(tools.queries_dir.glob("*.json")) == []

    assert_rejected({**ref, "path": ["Wrong"]}, "does not match")

    saved = tools.save_metric_query(
        name="scores",
        query={
            "metric": ref,
            "dimensions": PRODUCT_ITEM,
            "filters": [{"dimension": "scores.item", "op": "in", "value": ["b", "i"]}],
        },
        goal="Scores by item",
        hypothesis="Only selected items appear",
    )
    assert saved.success == 1, saved.error
    actual = json.loads((tools.queries_dir / "scores.json").read_text(encoding="utf-8"))
    direct = _rows(
        query_tool.query_metrics(
            metrics=["score_total"],
            dimensions=PRODUCT_ITEM,
            where="scores.item IN ('b', 'i')",
        ),
    )
    assert {(row["product"], row["item"]): float(row["score_total"]) for row in actual["rows"]} == {
        (row["product"], row["item"]): float(row["score_total"]) for row in direct
    }
    assert actual["source"] == {"kind": "metric", "metric": ref}
    recipe = json.loads((tools.queries_dir / "scores.metric.json").read_text(encoding="utf-8"))
    assert recipe["generated_sql"] == actual["sql"]
    assert recipe["metric_tables"] == ["main.activity_scores"]


@pytest.mark.parametrize("product", ["p2", "no_matching_product"])
@pytest.mark.parametrize("root_model", [False, True])
@pytest.mark.parametrize("snapshot_format", ["short", "full", "named", "inline", "legacy"])
def test_standalone_published_metric_uses_frozen_model_after_studio_model_changes(
    query_tool, monkeypatch, tmp_path, product, root_model, snapshot_format
):
    """An artifact-only viewer has no Studio files or subject index."""
    import hashlib
    from contextvars import ContextVar

    from datus.api.models.base_models import Result
    from datus.api.services.dashboard_service import DashboardService
    from datus.schemas.metric_artifact_query import MetricQueryFile
    from datus.tools.func_tool import DashboardArtifactTools, metric_artifact_tools
    from datus.utils.async_utils import run_async
    from datus.utils.metric_artifact_models import resolve_metric_query_snapshot

    ref = {"path": [], "name": "score_total"}
    monkeypatch.setattr(
        query_tool,
        "metric_record",
        lambda **kwargs: FuncToolResult(
            success=1,
            result={**ref, "dimensions": [{"name": "scores.product"}]},
        ),
    )
    tools = DashboardArtifactTools(
        agent_config=query_tool.agent_config,
        db_func_tool=DBFuncTool(agent_config=query_tool.agent_config),
        semantic_tools=query_tool,
    )
    assert tools.start_new_dashboard("published_scores", "Scores", "Pinned model").success == 1
    saved = tools.save_metric_query_template(
        name="scores",
        query={
            "metric": ref,
            "dimensions": ["scores.product"],
            "filters": [
                {"dimension": "scores.product", "value": {"param": "product"}},
            ],
        },
        goal="Product scores",
        hypothesis="Only selected product appears",
        params=[{"name": "product", "type": "string", "required": True}],
        sample_params={"product": "p1"},
    )
    assert saved.success == 1, saved.error
    recipe = MetricQueryFile.model_validate_json((tools.queries_dir / "scores.metric.json").read_text(encoding="utf-8"))
    assert recipe.model_snapshot_path == f"models/{recipe.model_revision[:16]}.yaml"
    if snapshot_format in ("full", "named"):
        renamed = f"models/{recipe.model_revision}.yaml" if snapshot_format == "full" else "models/flights.yml"
        (tools.queries_dir.parent / recipe.model_snapshot_path).rename(tools.queries_dir.parent / renamed)
        recipe = MetricQueryFile.model_validate({**recipe.model_dump(), "model_snapshot_path": renamed})
    recipe = resolve_metric_query_snapshot(recipe, artifact_dir=tools.queries_dir.parent)
    if snapshot_format == "inline":
        recipe = MetricQueryFile.model_validate(
            {**recipe.model_dump(), "schema_version": "1.0", "model_snapshot_path": None}
        )
    if snapshot_format == "legacy":
        # Published before Dosi 0.2.3: the frozen model is still in the 0.2 format.
        legacy = MODEL_PATH.read_text(encoding="utf-8")
        recipe = MetricQueryFile.model_validate(
            {
                **recipe.model_dump(),
                "schema_version": "1.0",
                "model_snapshot_path": None,
                "model_snapshot": legacy,
                "model_revision": hashlib.sha256(legacy.encode("utf-8")).hexdigest(),
            }
        )
    if root_model:
        recipe = recipe.model_copy(update={"model_path": "model.yaml"})
    meta = (tools.queries_dir / "scores.params.json").read_text(encoding="utf-8")
    direct = _rows(
        query_tool.query_metrics(
            metrics=["score_total"],
            dimensions=["scores.product"],
            where=f"scores.product = '{product}'",
        ),
    )
    studio_model = Path(query_tool.runtime.artifact_metric_binding("score_total")["model_path"])
    # The Studio model as published. Dosi upgraded this copy of the 0.2 fixture
    # in place the first time it loaded it, before the recipe was saved.
    published_model = studio_model.read_text(encoding="utf-8")
    studio_model.unlink()
    # The publication's artifact-only root is empty, and the live model is gone.
    viewer = AgentConfig(
        nodes={"semantic": NodeConfig(model="mock", input=None)},
        home=str(tmp_path / "viewer_home"),
        project_name="published_metric_viewer",
        project_root=str(tmp_path / "empty_viewer"),
        target="mock",
        models={"mock": {"type": "openai", "api_key": "unused", "model": "unused", "base_url": "http://127.0.0.1:1"}},
        services={
            "datasources": {
                "window_filters": {"type": "duckdb", "uri": str(tmp_path / "window_filters.duckdb"), "default": True}
            }
        },
    )

    viewer.current_datasource = "window_filters"

    # The request context established at version resolution must reach the
    # actual Dosi query even when execution moves to the dashboard pool.
    viewer_version = ContextVar("viewer_version")
    observed_versions = []
    execute = metric_artifact_tools.execute_published_metric_query

    def observe_execution(*args, **kwargs):
        observed_versions.append(viewer_version.get())
        return execute(*args, **kwargs)

    monkeypatch.setattr(metric_artifact_tools, "execute_published_metric_query", observe_execution)

    async def loader(version):
        assert version == 3
        viewer_version.set(version)
        return Result(success=True, data=(recipe, meta))

    with patch("datus.tools.func_tool.semantic_tools.MetricRAG"):
        result = run_async(
            DashboardService(agent_config=viewer).run_query(
                project_files_root=Path(viewer.project_root),
                dashboard_slug="published_scores",
                query_slug="scores",
                params={"product": product},
                published_version=3,
                published_template_loader=loader,
            )
        )
    assert result.success is True, result.errorMessage
    assert observed_versions == [3]
    assert result.data.rows == [{"product": row["product"], "score_total": float(row["score_total"])} for row in direct]
    assert result.data.source == {"kind": "metric", "metric": ref}
    assert [column.name for column in result.data.columns] == ["product", "score_total"]
    assert result.data.row_count == len(direct)
    assert recipe.model_snapshot == (
        MODEL_PATH.read_text(encoding="utf-8") if snapshot_format == "legacy" else published_model
    )


@pytest.mark.parametrize("dimensions", [["scores.product"], PRODUCT_ITEM])
def test_metric_artifact_preserves_native_projection_when_no_rows_match(query_tool, monkeypatch, dimensions):
    """An empty result retains the exact grouped projection from the real engine."""
    import json

    ref = {"path": [], "name": "score_total"}
    monkeypatch.setattr(
        query_tool,
        "metric_record",
        lambda **kwargs: FuncToolResult(
            success=1, result={**ref, "dimensions": [{"name": item} for item in PRODUCT_ITEM]}
        ),
    )
    native = query_tool.query_metrics(
        metrics=[ref["name"]], dimensions=dimensions, where="scores.product = 'no_matching_product'"
    )
    assert native.success == 1, native.error
    assert native.result["data"] == []
    tools = ReportArtifactTools(
        agent_config=query_tool.agent_config,
        db_func_tool=DBFuncTool(agent_config=query_tool.agent_config),
        semantic_tools=query_tool,
    )
    assert tools.start_new_report("empty_scores", "Scores", "Empty native result").success == 1
    saved = tools.save_metric_query(
        name="scores",
        query={
            "metric": ref,
            "dimensions": dimensions,
            "filters": [{"dimension": "scores.product", "value": "no_matching_product"}],
        },
        goal="Scores for an absent product",
        hypothesis="An unmatched filter returns an empty result",
    )
    assert saved.success == 1, saved.error
    actual = json.loads((tools.queries_dir / "scores.json").read_text(encoding="utf-8"))
    assert actual["rows"] == []
    assert actual["row_count"] == 0
    assert [column["name"] for column in actual["columns"]] == native.result["columns"]
    assert {column["name"]: column["type"] for column in actual["columns"]} == {
        **{item.removeprefix("scores."): "string" for item in dimensions},
        "score_total": "number",
    }
    assert tools._validate_metric_queries("report") is None


def test_published_dashboard_keeps_distinct_native_models(query_tool, monkeypatch):
    """Two model files keep their own calculations after Studio files disappear."""
    import yaml

    from datus.schemas.metric_artifact_query import MetricQueryFile
    from datus.tools.func_tool import DashboardArtifactTools
    from datus.tools.func_tool.metric_artifact_tools import execute_published_metric_query
    from datus.utils.artifact_files import iter_artifact_files
    from datus.utils.metric_artifact_models import resolve_metric_query_snapshot

    model_path = Path(query_tool.runtime.artifact_metric_binding("score_total")["model_path"])
    second = yaml.safe_load(model_path.read_text())
    model = second
    model["name"] = "double_scores"
    model["metrics"] = [model["metrics"][0]]
    model["metrics"][0]["name"] = "score_double"
    model["metrics"][0]["expression"] = {"sql": "2 * SUM(scores.score)"}
    second_path = model_path.with_name("double.yaml")
    second_path.write_text(yaml.safe_dump(second), encoding="utf-8")
    db_tool = DBFuncTool(agent_config=query_tool.agent_config)
    tools = DashboardArtifactTools(
        agent_config=query_tool.agent_config, db_func_tool=db_tool, semantic_tools=query_tool
    )
    assert tools.start_new_dashboard("two_models", "Scores", "Distinct models").success == 1

    def assert_rejected(path, diagnostic):
        result = tools.save_metric_query_template(
            name="score_total",
            query={"metric": {"path": path, "name": "score_total"}},
            goal="score_total",
            hypothesis="Each model retains its calculation",
            params=[],
            sample_params={},
        )
        assert result.success == 0
        assert diagnostic in result.error
        assert list(tools.queries_dir.glob("*.metric.json")) == []

    assert_rejected(["Wrong"], "does not match")

    for metric in ("score_total", "score_double"):
        result = tools.save_metric_query_template(
            name=metric,
            query={"metric": {"name": metric}},
            goal=metric,
            hypothesis="Each model retains its calculation",
            params=[],
            sample_params={},
        )
        assert result.success == 1, result.error
    assert tools._validate_metric_queries("dashboard") is None
    artifact = tools.queries_dir.parent
    files = {
        path.relative_to(artifact).as_posix(): path.read_bytes().decode("utf-8")
        for path in iter_artifact_files(artifact, "dashboard")
    }
    recipes = [
        MetricQueryFile.model_validate_json(files[f"queries/{metric}.metric.json"])
        for metric in ("score_total", "score_double")
    ]
    assert len({recipe.model_path for recipe in recipes}) == 2
    assert len({recipe.model_snapshot_path for recipe in recipes}) == 2
    model_path.unlink()
    second_path.unlink()
    for recipe, expected in zip(recipes, (151.0, 302.0)):
        resolved = resolve_metric_query_snapshot(recipe, files=files)
        payload, _ = execute_published_metric_query(
            resolved,
            semantic_tools=query_tool,
            runtime_config=query_tool.runtime.config,
            db_tool=db_tool,
            params={},
            policy_context={},
        )
        assert payload.rows == [{recipe.metric.name: expected}]


@pytest.mark.parametrize("published, expected", [(False, {"p1": 240.0, "p2": 62.0}), (True, {"p1": 120.0, "p2": 31.0})])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.asyncio
async def test_dashboard_preview_uses_project_model_and_published_query_uses_frozen_model(
    query_tool, monkeypatch, published, expected, legacy
):
    import hashlib

    import yaml

    from datus.api.services.dashboard_service import DashboardService
    from datus.schemas.gen_visual_dashboard_models import QueryTemplateMetaFile
    from datus.schemas.metric_artifact_query import MetricQueryFile

    config = query_tool.agent_config
    root = Path(config.project_root)
    model = root / "subject/semantic_models/window_filters/model.yaml"
    document = yaml.safe_load(model.read_text())
    snapshot = (
        {"version": document["version"], "semantic_model": [{k: v for k, v in document.items() if k != "version"}]}
        if legacy
        else document
    )
    content = yaml.safe_dump(snapshot, sort_keys=False)
    metric = {"path": ["Commerce"], "name": "score_total"}
    query = MetricQueryFile(
        name="scores",
        goal="Scores by product",
        metric=metric,
        dimensions=["scores.product"],
        datasource="window_filters",
        model_path=model.relative_to(root).as_posix(),
        model_revision=hashlib.sha256(content.encode()).hexdigest(),
        model_snapshot=content,
        metric_detail=metric,
        captured_at="2026-10-15T00:00:00Z",
    )
    meta = QueryTemplateMetaFile(
        slug="scores",
        datasource="window_filters",
        params=[],
        columns=[{"name": "product", "type": "string"}, {"name": "score_total", "type": "number"}],
        sample_row_count=2,
        saved_at=query.captured_at,
    )
    document["metrics"][0]["expression"] = {"sql": "2 * SUM(scores.score)"}
    updated = yaml.safe_dump(document, sort_keys=False)
    model.write_text(updated)
    db = DBFuncTool(agent_config=config, read_only=True)
    monkeypatch.setattr("datus.tools.func_tool.DBFuncTool", lambda **kwargs: db)
    monkeypatch.setattr("datus.tools.func_tool.semantic_tools.SemanticTools", lambda **kwargs: query_tool)

    result = await DashboardService(agent_config=config)._run_metric_query(
        query, meta, {}, root, {}, published=published
    )

    assert result.success is True, result.errorMessage
    assert {row["product"]: row["score_total"] for row in result.data.rows} == expected
    assert model.read_text() == updated
    assert query.model_snapshot == content


def test_where_scopes_a_metric_composed_from_rank(query_tool):
    model = Path(query_tool.runtime.artifact_metric_binding("score_total")["model_path"])
    document = yaml.safe_load(model.read_text())
    document["metrics"].append(
        {
            "name": "doubled_rank",
            "expression": {"sql": "2 * SUM(scores.score)"},
            "nonportable_extensions": [
                {"vendor_name": "DATUS", "data": {"v": "1.4", "derive": {"type": "compose", "expr": "2 * item_rank"}}}
            ],
        }
    )
    model.write_text(yaml.safe_dump(document))
    result = query_tool.query_metrics(metrics=["doubled_rank"], dimensions=PRODUCT_ITEM, where="scores.item = 'b'")
    assert [(r["product"], r["item"], float(r["doubled_rank"])) for r in _rows(result)] == [("p1", "b", 2)]


@pytest.fixture
def shop(query_tool, tmp_path):
    config = query_tool.agent_config
    # Keep this fixture's DuckDB file separate in the process-wide connection pool.
    config.services.datasources[config.current_datasource].datasource_id = tmp_path.name
    model = config.path_manager.semantic_model_path(config.current_datasource) / "shop.yml"
    model.write_bytes((FIXTURE_DIR.parent / "derived_shop/model.yaml").read_bytes())
    with duckdb.connect(str(tmp_path / "window_filters.duckdb")) as connection:
        connection.execute("""
            CREATE TABLE orders(customer_id INTEGER, order_day DATE, channel VARCHAR, category VARCHAR, amount INTEGER);
            INSERT INTO orders VALUES
            (1, '2025-01-01', 'online', 'Electronics', 710),
            (1, '2025-01-02', 'store', 'Electronics', 120),
            (2, '2025-02-01', 'store', 'Books', 600)
        """)
    return model


@pytest.mark.asyncio
async def test_native_metric_metadata_and_cross_file_identity(query_tool, shop):
    from datus.tools.semantic_tools.dosi.authoring import DosiAuthoringError

    runtime = query_tool.runtime
    catalog = {m.name: m for m in await runtime.list_metrics(path=["Sales", "Revenue"])}
    inherited = catalog["customer_month.revenue"]
    assert inherited.path == ["Sales", "Revenue"]
    assert (inherited.unit, inherited.format) == ("USD", "#,##0.00")
    assert catalog["orders.revenue"].metadata["owner"] == "Finance"
    with pytest.raises(DosiAuthoringError, match="not found"):
        runtime.read_metric_source(inherited.name)

    other = yaml.safe_load(shop.read_text())
    other["name"] = "other"
    other["datasets"][0]["name"] = "other_orders"
    other["datasets"][1]["nonportable_extensions"][0]["data"]["derived"]["query"]["metrics"] = ["other_orders.revenue"]
    other["datasets"][1]["nonportable_extensions"][0]["data"]["derived"]["query"]["group_by"] = [
        "other_orders.customer_id"
    ]
    other["metrics"] = []
    sibling = shop.with_name("other.yml")
    sibling.write_text(yaml.safe_dump(other))
    validation = await runtime.validate_semantic(semantic_model_name="shop")
    assert not validation.valid
    assert any("duplicate_metric: 'customer_month.revenue'" in issue.message for issue in validation.issues)


@pytest.mark.asyncio
async def test_where_changes_share_population_and_preview_refuses_metrics(query_tool, shop):
    from datus.api.models.explorer_models import MetricPreviewInput
    from datus.api.services.explorer_service import ExplorerService

    runtime = query_tool.runtime
    result = await runtime.query_metrics(
        ["orders.revenue"], dimensions=["orders.channel"], where="orders.channel = 'online'"
    )
    assert len(result.data) == 1 and list(result.data[0].values()) == ["online", 710]
    shares = await runtime.query_metrics(["category_share"], dimensions=["orders.category"])
    assert sorted(row["category_share"] for row in shares.data) == pytest.approx([600 / 1430, 830 / 1430])
    filtered = await runtime.query_metrics(
        ["category_share"], dimensions=["orders.category"], where="orders.category = 'Electronics'"
    )
    assert [row["category_share"] for row in filtered.data] == [1.0]
    service = ExplorerService(query_tool.agent_config)
    response = await service.preview_metric(
        MetricPreviewInput(subject_path=["Sales", "Revenue", "orders.revenue"], where="orders.revenue > 1000")
    )
    assert response.success is True, response.errorMessage
    assert response.data.preflight_error.code == "metric_in_where"
    assert "before" in response.data.preflight_error.message


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["live", "fallback", "published"])
async def test_inherited_metric_dashboard_rechecks_current_grants(query_tool, shop, monkeypatch, mode):
    import json

    from datus.api.services.dashboard_service import DashboardService, _load_local_template_pair
    from datus.tools.func_tool import DashboardArtifactTools
    from datus.tools.func_tool._visual_artifact_helpers import coerce_uses_arg

    config = query_tool.agent_config
    reader = "gen_visual_dashboard"
    scope = {"metrics": "Sales"}
    config.agentic_nodes[reader] = {"scoped_context": scope}
    semantic = SemanticTools(config, sub_agent_name=reader, enforce_metric_scope=True)
    semantic.metric_rag.upsert_batch(
        [
            {
                "name": "orders.revenue",
                "subject_path": ["Sales", "Revenue"],
                "yaml_path": str(shop),
                "semantic_model_name": "shop",
                "description": "Sales amount",
            },
            {
                "name": "returns.customer_count",
                "subject_path": ["Returns"],
                "yaml_path": str(shop),
                "semantic_model_name": "shop",
                "description": "Customers with returns",
            },
        ]
    )
    metric = {"name": "customer_month.revenue"}
    assert metric["name"] in semantic.engine_tools().call("list_metrics", {}).result
    refs = coerce_uses_arg({"metrics": [metric]}, semantic_tools=semantic)
    assert refs.metrics[0].path == ["Sales", "Revenue"]
    result = semantic.query_metrics(metrics=[metric["name"]])
    assert float(next(iter(_rows(result)[0].values()))) == 1430

    tools = DashboardArtifactTools(
        agent_config=config, db_func_tool=DBFuncTool(agent_config=config), semantic_tools=semantic
    )
    assert tools.start_new_dashboard("retail", "Sales", "Revenue").success == 1

    def save(name):
        return tools.save_metric_query_template(
            name=name, query={"metric": metric}, goal="Revenue", hypothesis="Sales total", params=[], sample_params={}
        )

    saved = save("sales")
    assert saved.success == 1, saved.error
    recipe = json.loads((tools.queries_dir / "sales.metric.json").read_text())
    assert recipe["metric"]["path"] == recipe["metric_detail"]["path"] == ["Sales", "Revenue"]
    root = Path(config.project_root)
    dashboard = DashboardService(config)
    pair = await _load_local_template_pair(root, "retail", "sales")

    async def load_published(version):
        assert version == 1
        return pair

    async def open_dashboard():
        return await dashboard.run_query(
            project_files_root=root,
            dashboard_slug="retail",
            query_slug="sales",
            params={},
            published_version=1 if mode == "published" else None,
            published_template_loader=load_published,
        )

    if mode != "live":
        # Prove the authorization check uses the snapshot even without a live model.
        content = shop.read_bytes()
        shop.unlink()
    opened = await open_dashboard()
    assert opened.success is True, opened.errorMessage
    assert list(opened.data.rows[0].values()) == [1430]
    execute = DBFuncTool.execute_read_enforced

    def revoke_during_read(*args, **kwargs):
        result = execute(*args, **kwargs)
        assert result.success and result.sql_return.num_rows == 1
        scope["metrics"] = "Returns"
        return result

    with monkeypatch.context() as change:
        change.setattr(DBFuncTool, "execute_read_enforced", revoke_during_read)
        revoked = await open_dashboard()
    assert scope["metrics"] == "Returns"
    assert not revoked.success and revoked.errorCode == "POLICY_DENIED" and revoked.data is None

    denied = await open_dashboard()
    assert not denied.success and denied.errorCode == "POLICY_DENIED", denied.errorMessage
    if mode != "live":
        shop.write_bytes(content)
    rejected = semantic.query_metrics(metrics=[metric["name"]])
    assert not rejected.success and rejected.result["code"] == "metric_outside_scope"
    assert "outside" in save("private").error
    assert not (tools.queries_dir / "private.metric.json").exists()
    # Even a stale or externally supplied grant for the alias is insufficient.
    monkeypatch.setattr(semantic, "_metric_subject_paths", lambda *a, **kw: {metric["name"]: ["Sales", "Revenue"]})
    rejected = semantic.query_metrics(metrics=[metric["name"]])
    assert not rejected.success and rejected.result["code"] == "metric_outside_scope"


@pytest.mark.asyncio
async def test_metric_without_directory_saves_an_explicit_empty_path(query_tool, shop):
    import json

    from datus.api.services.dashboard_service import DashboardService
    from datus.tools.func_tool import DashboardArtifactTools

    config = query_tool.agent_config
    tools = DashboardArtifactTools(
        agent_config=config, db_func_tool=DBFuncTool(agent_config=config), semantic_tools=query_tool
    )
    assert tools.start_new_dashboard("legacy", "Sales", "Quantity").success == 1
    saved = tools.save_metric_query_template(
        name="quantity",
        query={"metric": {"name": "quantity_total"}},
        goal="Quantity",
        hypothesis="All orders",
        params=[],
        sample_params={},
    )
    assert saved.success == 1, saved.error
    recipe = json.loads((tools.queries_dir / "quantity.metric.json").read_text())
    assert recipe["metric"]["path"] == recipe["metric_detail"]["path"] == []
    opened = await DashboardService(config).run_query(
        project_files_root=Path(config.project_root), dashboard_slug="legacy", query_slug="quantity", params={}
    )
    assert opened.success is True, opened.errorMessage
    assert opened.data.rows == [{"quantity_total": 3}]
