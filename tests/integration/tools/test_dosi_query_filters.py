# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Metric queries against the real Dosi binding: where a filter applies, what a modeling agent
compares, and the queries that reports and dashboards save."""

from __future__ import annotations

import csv
import io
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

# What an agent that writes the models compares its results with.
COMPARING_GROUPS = ("query", "materialization")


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


def _rows(result) -> list[dict[str, str]]:
    """The rows of a successful query, as text."""
    assert result.success == 1, result.error
    return [{name: str(value) for name, value in row.items()} for row in result.result["data"]]


def _by_item(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    return {(row["product"], row["item"]): row for row in rows}


def _modeling_call(query_tool: SemanticTools):
    """The engine's tools as an agent that writes the models calls them."""
    return SemanticTools(agent_config=query_tool.agent_config, tool_groups=COMPARING_GROUPS).engine_tools().call


def _table(answer) -> list[list[str]]:
    """The header and the sorted rows of an answer to an agent, below its notes."""
    assert answer.success == 1, answer.error
    header, *rows = csv.reader(io.StringIO(answer.result.split("\n\n", 1)[1]))
    return [header, *sorted(rows)]


def _reference(db: DBFuncTool, sql: str) -> list[list[str]]:
    """The same for a reference SELECT."""
    answer = db.read_query(sql, compress=False)
    assert answer.success == 1, answer.error
    header = list(answer.result[0])
    return [header, *sorted([str(row[name]) for name in header] for row in answer.result)]


def test_business_verification_compares_explicit_window_queries_without_changing_scope(query_tool, tmp_path):
    """A ranking agrees with its reference SELECT where both rank the same rows, and
    ``materialize_verify`` tells a stored ranking of all items from one of the selected items."""
    import yaml

    config = query_tool.agent_config
    ranks = "SELECT product, item, RANK() OVER (PARTITION BY product ORDER BY SUM(score) DESC) AS item_rank"
    population = f"{ranks} FROM main.activity_scores GROUP BY product, item"
    selected = "item IN ('b', 'i')"
    with duckdb.connect(str(tmp_path / "window_filters.duckdb")) as connection:
        connection.execute(f"CREATE TABLE main.ranks AS {population}")
        connection.execute(
            f"CREATE TABLE main.other_ranks AS {population.replace(' GROUP', f' WHERE {selected} GROUP')}"
        )
    model = Path(config.project_root) / "subject/semantic_models/window_filters/model.yaml"
    document = yaml.safe_load(model.read_text(encoding="utf-8"))
    ranking = {"metrics": ["item_rank"], "group_by": PRODUCT_ITEM}
    for table in ("ranks", "other_ranks"):
        derived = {"v": "1.17", "requires": ["derived"], "derived": {"query": ranking}}
        document["datasets"].append(
            {
                "name": table,
                "source": f"main.{table}",
                "primary_key": ["product", "item"],
                "fields": [],
                "nonportable_extensions": [{"vendor_name": "DATUS", "data": derived}],
            }
        )
    model.write_text(yaml.safe_dump(document), encoding="utf-8")

    call = _modeling_call(query_tool)
    db = DBFuncTool(agent_config=config, read_only=True)
    shown = _table(call("query_metrics", {**ranking, "having": f"scores.{selected}"}))
    assert shown == _reference(db, f"SELECT * FROM ({population}) WHERE {selected}")
    among_selected = _table(call("query_metrics", {**ranking, "where_sql": f"scores.{selected}"}))
    assert among_selected == _reference(db, "SELECT * FROM main.other_ranks")
    assert shown != among_selected

    verified = call("materialize_verify", {"full": True})
    assert verified.success == 1, verified.error
    lines = verified.result.splitlines()
    assert dict(line.split(" | ")[:2] for line in lines if " rows " in line and " | " in line) == {
        "ranks (main.ranks)": "passed",
        "other_ranks (main.other_ranks)": "failed materialization_mismatch",
    }
    assert "  item=b, product=p1 | definition 3 | table 1" in lines
    assert db.execute_sql("DELETE FROM main.ranks").success == 0
    assert _reference(db, "SELECT COUNT(*) AS n FROM main.ranks") == [["n"], ["10"]]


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
    """A query names its time column as the reference does, and both sides give the same dates:
    at a grain, the first day of the period."""
    period = f"DATE_TRUNC('{grain}', {{}})" if grain else "{}"
    column = mapping.rpartition(".")[2]
    query = {
        "metrics": ["score_total"],
        "group_by": [f"{period.format(dimension)} AS {column}"],
        "where_sql": "scores.product = 'p1'",
    }
    reference = (
        f"SELECT CAST({period.format('day')} AS DATE) AS {column}, SUM(score) AS score_total "
        "FROM main.activity_scores WHERE product = 'p1' GROUP BY 1"
    )
    answer = _table(_modeling_call(query_tool)("query_metrics", query))
    assert answer == _reference(DBFuncTool(agent_config=query_tool.agent_config, read_only=True), reference)
    assert answer[0] == [column, "score_total"] and answer[1][0] == "2025-06-01"
    assert len(answer) == (2 if grain else 6)


def test_where_keeps_the_whole_population_ranks_and_context_filter_rescopes_them(query_tool):
    """The same predicate answers two different questions.

    ``where`` shows the selected items' ranks among every item of their
    product: the kept rows carry exactly the rank and partition count the
    unfiltered query gives them. ``context_filter`` ranks the selected items
    against each other only, so each is first of a partition of one.
    """
    unfiltered = _by_item(_rows(query_tool.query_metrics(metrics=RANKING, dimensions=PRODUCT_ITEM)))
    selected = {("p1", "b"), ("p2", "i")}

    shown = _by_item(
        _rows(
            query_tool.query_metrics(metrics=RANKING, dimensions=PRODUCT_ITEM, where="scores.item IN ('b', 'i')"),
        )
    )
    assert set(shown) == selected
    for key, row in shown.items():
        assert (row["item_rank"], row["items_in_product"]) == (
            unfiltered[key]["item_rank"],
            unfiltered[key]["items_in_product"],
        )
    assert all(row["items_in_product"] == "5" for row in shown.values())
    assert [shown[key]["item_rank"] for key in sorted(selected)] == ["3", "2"]

    rescoped = _by_item(
        _rows(
            query_tool.query_metrics(
                metrics=RANKING, dimensions=PRODUCT_ITEM, context_filter="scores.item IN ('b', 'i')"
            ),
        )
    )
    assert set(rescoped) == selected
    assert all((row["item_rank"], row["items_in_product"]) == ("1", "1") for row in rescoped.values())


def test_where_on_a_selected_metric_filters_the_result_rows(query_tool):
    rows = _rows(
        query_tool.query_metrics(metrics=["score_total"], dimensions=PRODUCT_ITEM, where="score_total > 20"),
    )
    assert {(row["product"], row["item"]) for row in rows} == {("p1", "d"), ("p1", "e")}
    assert all(float(row["score_total"]) > 20 for row in rows)


def test_where_on_an_unselected_metric_is_refused_with_a_retry(query_tool):
    result = query_tool.query_metrics(metrics=["score_total"], dimensions=PRODUCT_ITEM, where="item_rank > 1")
    assert result.success == 0
    payload = result.result
    assert payload["code"] == "result_filter_metric_not_selected"
    assert payload["suggested_retry"] == {"metrics": ["score_total", "item_rank"]}
    assert "item_rank" in result.error

    retried = query_tool.query_metrics(
        metrics=payload["suggested_retry"]["metrics"], dimensions=PRODUCT_ITEM, where="item_rank > 1"
    )
    rows = _rows(retried)
    assert rows, "the suggested retry must be a runnable query"
    assert all(int(row["item_rank"]) > 1 for row in rows)


def test_metric_artifact_uses_real_engine_and_enforced_connector(query_tool, monkeypatch):
    """A saved grouped metric agrees with native execution, including filters."""
    import json

    ref = {"path": ["Scores"], "name": "score_total"}
    monkeypatch.setattr(
        query_tool,
        "metric_record",
        lambda **kwargs: FuncToolResult(
            success=1,
            result={**ref, "dimensions": [{"name": item} for item in PRODUCT_ITEM]},
        ),
    )
    tools = ReportArtifactTools(
        agent_config=query_tool.agent_config,
        db_func_tool=DBFuncTool(agent_config=query_tool.agent_config),
        semantic_tools=query_tool,
    )
    assert tools.start_new_report("metric_engine", "Scores", "Native metric integration").success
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
    assert saved.success, saved.error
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

    from datus.api.models.base_models import Result
    from datus.api.services.dashboard_service import DashboardService
    from datus.schemas.metric_artifact_query import MetricQueryFile
    from datus.tools.func_tool import DashboardArtifactTools
    from datus.utils.async_utils import run_async
    from datus.utils.metric_artifact_models import resolve_metric_query_snapshot

    ref = {"path": ["Scores"], "name": "score_total"}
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

    async def loader(version):
        assert version == 3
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

    ref = {"path": ["Scores"], "name": "score_total"}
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
    monkeypatch.setattr(
        query_tool, "metric_record", lambda name, path: FuncToolResult(success=1, result={"name": name, "path": path})
    )
    db_tool = DBFuncTool(agent_config=query_tool.agent_config)
    tools = DashboardArtifactTools(
        agent_config=query_tool.agent_config, db_func_tool=db_tool, semantic_tools=query_tool
    )
    assert tools.start_new_dashboard("two_models", "Scores", "Distinct models").success == 1
    for metric in ("score_total", "score_double"):
        result = tools.save_metric_query_template(
            name=metric,
            query={"metric": {"path": ["Scores"], "name": metric}},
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
            resolved, runtime_config=query_tool.runtime.config, db_tool=db_tool, params={}, policy_context={}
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


def test_mixed_conditions_preserve_input_and_result_scopes(query_tool):
    result = query_tool.query_metrics(
        metrics=["score_total"],
        dimensions=PRODUCT_ITEM,
        where="scores.score > 5 AND (score_total >= 9 OR score_total = 5)",
        context_filter="scores.product = 'p2'",
    )
    assert [(r["product"], r["item"]) for r in _rows(result)] == [("p2", "j")]


def test_where_keeps_population_for_a_metric_composed_from_rank(query_tool):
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
    assert [(r["product"], r["item"], float(r["doubled_rank"])) for r in _rows(result)] == [("p1", "b", 6)]
