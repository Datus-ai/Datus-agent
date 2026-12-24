# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Every key the bundled Dosi engine publishes on a metric or dataset
description is either shown to the agent by ``get_metric`` / ``get_dataset`` or
withheld on purpose.

The descriptions grow on the engine side; this layer renders keys by name.
When the two drift, the agent silently loses what the engine already answers —
that is how ``params`` and ``required_dimensions`` once went missing from
``get_metric``. A key the engine adds fails here until it is classified below."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from datus.tools.func_tool.semantic_tools import render_dataset_detail, render_metric_detail
from datus.tools.semantic_tools.dosi.engine import load_binding

pytestmark = [pytest.mark.acceptance, pytest.mark.nightly]

MODELS = Path(__file__).parents[2] / "data" / "semantic_models"
MODEL_PATHS = [MODELS / "window_filters" / "model.yaml", MODELS / "attribution" / "model.yaml"]


def _engine(model_path: Path):
    # As text: Dosi rewrites a 0.2 model file it opens by path, and these are
    # shared fixtures other suites read.
    return load_binding().Engine(model_text=model_path.read_text(encoding="utf-8"), mode="datus")


# Metric keys get_metric renders.
METRIC_SHOWN = {
    "display_name",
    "desired_direction",
    "ai_context",
    "description",
    "kind",
    "expr",
    "datasets",
    "dimension_datasets",
    "window",
    "compares_across",
    "lods",
    "params",
    "required_dimensions",
    "requires_time_axis",
    "time_granularities",
    # Only a tool that cannot explain the metric is named.
    "attribution",
}
# Metric keys withheld, or shown in another form.
METRIC_WITHHELD = {
    # The caller named it.
    "name",
    # Compiled measure names: unusable as tool arguments.
    "measures",
    "explicit_measure",
    # `time` says what a query can do with the axis; the column is in get_dataset.
    "time_dimension",
    # The same declaration as `params`, as a JSON schema.
    "param_schema",
    # `window` in full; these restate two of its keys.
    "window_family",
    "window_function",
    # `expr` states the derivation in one line.
    "derive",
    "derive_family",
    "derive_base",
    "derive_expr",
    "subset_of",
    "derive_members",
    "leaf_measures",
    # `dimension_datasets` applies it.
    "conformed_dimensions",
    # Time bucket completion is not a query_metrics argument.
    "complete",
}
# Dataset keys get_dataset renders.
DATASET_SHOWN = {
    "display_name",
    "ai_context",
    "description",
    "source",
    "primary_time_dimension",
    "primary_key",
    "fields",
    "relationships",
}
DATASET_WITHHELD = {"name"}
FIELD_SHOWN = {
    "display_name",
    "ai_context",
    "name",
    "description",
    "expr",
    "reads",
    "datasets",
    "time_axis",
    "is_time",
    "time_format",
    "is_dimension",
}


@pytest.mark.parametrize("model_path", MODEL_PATHS, ids=lambda p: p.parent.name)
def test_every_metric_key_is_classified_and_rendered(model_path):
    engine = _engine(model_path)

    for row in engine.metrics():
        detail = engine.metric(row["name"])
        unclassified = set(detail) - METRIC_SHOWN - METRIC_WITHHELD
        assert not unclassified, f"classify the engine's new metric keys {sorted(unclassified)}"
        text = render_metric_detail(detail)
        expected_expr = [f"expr: {' '.join(detail['expr'].split())}"] if detail.get("expr") else []
        assert [line for line in text.splitlines() if line.startswith("expr: ")] == expected_expr, row["name"]
        for dataset in detail.get("datasets") or []:
            assert dataset in text, row["name"]
        for lod in detail["lods"]:
            assert f"lod: {lod['alias']}: {lod['expr']}" in text.splitlines()
        for param in detail.get("params") or []:
            assert f"- {param['name']} " in text, row["name"]
        for dimension in detail.get("required_dimensions") or []:
            assert dimension in text, row["name"]
        assert ("requires_time_axis: true" in text) == bool(detail.get("requires_time_axis")), row["name"]


@pytest.mark.parametrize("model_path", MODEL_PATHS, ids=lambda p: p.parent.name)
def test_every_dataset_key_is_classified_and_rendered(model_path):
    engine = _engine(model_path)

    for row in engine.datasets():
        detail = engine.dataset(row["name"])
        unclassified = set(detail) - DATASET_SHOWN - DATASET_WITHHELD
        assert not unclassified, f"classify the engine's new dataset keys {sorted(unclassified)}"
        text = render_dataset_detail(detail)
        for field in detail["fields"]:
            unclassified = set(field) - FIELD_SHOWN
            assert not unclassified, f"classify the engine's new field keys {sorted(unclassified)}"
            assert field["name"] in text, (row["name"], field["name"])
        for relationship in detail.get("relationships") or []:
            assert f"{relationship['cardinality']} {relationship['to']}" in text, row["name"]


@pytest.mark.asyncio
@pytest.mark.parametrize("extension", ["yaml", "json"])
async def test_metric_preview_exposes_native_sibling_metric_compile_failure(tmp_path, monkeypatch, extension):
    """A metric that does not compile leaves its siblings queryable, and asking
    for it gives Dosi's reason rather than "unknown metric"."""
    import json

    import yaml

    from datus.api.models.explorer_models import SubjectPathInput
    from datus.api.services.explorer_service import ExplorerService
    from datus.tools.semantic_tools.dosi.config import DosiConfig
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    document = {
        "version": "0.2.0.dev0",
        "name": "goods_flow",
        "datasets": [
            {
                "name": "goods",
                "source": "goods",
                "fields": [
                    {
                        "name": "loss_qty",
                        "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "loss_qty"}]},
                    }
                ],
            }
        ],
        "metrics": [
            {"name": name, "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": expression}]}}
            for name, expression in [("loss_rate", "SUM(goods.loss_qty)"), ("sales_aum", "SUM(missing_price)")]
        ],
    }
    path = tmp_path / f"goods.{extension}"
    path.write_text(json.dumps(document) if extension == "json" else yaml.safe_dump(document))
    runtime = DosiRuntime(DosiConfig(semantic_models_path=str(tmp_path)))
    monkeypatch.setattr(
        "datus.tools.func_tool.semantic_tools.SemanticTools",
        lambda *args, **kwargs: SimpleNamespace(runtime=runtime),
    )
    service = ExplorerService.__new__(ExplorerService)
    service.agent_config = SimpleNamespace(current_db_config=lambda datasource: None)
    service.datasource_id = "warehouse"
    service.sub_agent_name = None
    service._semantic_model_path_provider = None

    result = await service.get_metric_dimensions(SubjectPathInput(subject_path=["goods_flow", "loss_rate"]))
    assert result.success is True, result.errorMessage
    assert [item.name for item in result.data.dimensions] == ["goods.loss_qty"]

    broken = await service.get_metric_dimensions(SubjectPathInput(subject_path=["goods_flow", "sales_aum"]))
    assert broken.success is False
    assert path.name in broken.errorMessage
    assert "sales_aum" in broken.errorMessage
    assert "missing_price" in broken.errorMessage
    assert "unknown metric" not in broken.errorMessage

    unknown = await service.get_metric_dimensions(SubjectPathInput(subject_path=["goods_flow", "sales_sum"]))
    assert unknown.success is False
    assert "unknown metric 'sales_sum'" in unknown.errorMessage


def test_metric_detail_names_the_rows_of_a_fixed_value():
    import yaml

    model = yaml.safe_load(MODEL_PATHS[0].read_text())
    model["datasets"][0]["fields"].append(
        {
            "name": "product_score",
            "expression": {"sql": "SUM(score)"},
            "custom_extensions": [
                {"vendor_name": "DATUS", "data": '{"v":"1.10","lod":{"expr":"fixed(score_total, scores.product)"}}'}
            ],
        }
    )
    model["metrics"].append({"name": "average_score", "expression": {"sql": "AVG(scores.product_score)"}})
    engine = load_binding().Engine(model_text=yaml.safe_dump(model))
    detail = render_metric_detail(engine.metric("average_score"))
    assert "lod: scores.product_score_src: fixed(score_total, product)" in detail.splitlines()
