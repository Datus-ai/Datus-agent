# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""What the bundled Dosi engine publishes on a metric or dataset reaches the agent: its own
``get_metric`` and ``get_dataset`` answers through the agent's tools, and the preview of a
metric that does not compile."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from datus.configuration.agent_config import AgentConfig, NodeConfig
from datus.tools.func_tool.semantic_tools import SemanticTools
from datus.tools.semantic_tools.dosi.engine import load_binding

pytestmark = [pytest.mark.acceptance, pytest.mark.nightly]

MODELS = Path(__file__).parents[2] / "data" / "semantic_models"
MODEL_PATHS = [MODELS / "window_filters" / "model.yaml", MODELS / "attribution" / "model.yaml"]


def _engine_and_agent(model_path: Path, root: Path):
    """The model in the engine, and the tools of an agent whose data source has it."""
    text = model_path.read_text(encoding="utf-8")
    config = AgentConfig(
        nodes={"semantic": NodeConfig(model="mock", input=None)},
        home=str(root / "home"),
        project_name="dosi_catalog_alignment",
        project_root=str(root / "workspace"),
        target="mock",
        models={"mock": {"type": "openai", "api_key": "unused", "model": "unused", "base_url": "http://127.0.0.1:1"}},
        services={"datasources": {"shop": {"type": "duckdb", "uri": str(root / "shop.duckdb"), "default": True}}},
    )
    config.current_datasource = "shop"
    models = Path(config.path_manager.semantic_model_path("shop"))
    models.mkdir(parents=True, exist_ok=True)
    (models / "model.yaml").write_text(text, encoding="utf-8")
    return load_binding().Engine(model_text=text, mode="datus"), SemanticTools(agent_config=config).engine_tools()


@pytest.mark.parametrize("model_path", MODEL_PATHS, ids=lambda p: p.parent.name)
def test_every_metric_key_is_classified_and_rendered(model_path, tmp_path):
    engine, agent = _engine_and_agent(model_path, tmp_path)
    assert agent.call("list_metrics", {}).success == 1

    for row in engine.metrics():
        detail = engine.metric(row["name"])
        answer = agent.call("get_metric", {"name": row["name"]})
        assert answer.success == 1, answer.error
        lines = answer.result.splitlines()
        assert f"expr: {' '.join(detail['expr'].split())}" in lines, answer.result
        assert f"datasets: {', '.join(detail['datasets'])}" in lines, answer.result
        params = [line for line in lines if line.startswith("- ")]
        assert params == [
            f"- {param['name']} {param['type']} = {param['default']} {param['allowed']}"
            for param in detail["params"] or []
        ]
        required = [line for line in lines if line.startswith("required: ")]
        expected = detail["required_dimensions"]
        assert required == ([f"required: {', '.join(expected)}"] if expected else []), answer.result
        excluded = ((detail["window"] or {}).get("partition") or {}).get("exclude", [])
        compared = [line for line in lines if line.startswith("compares_across: ")]
        assert compared == ([f"compares_across: {', '.join(excluded)}"] if excluded else []), answer.result


@pytest.mark.parametrize("model_path", MODEL_PATHS, ids=lambda p: p.parent.name)
def test_every_dataset_key_is_classified_and_rendered(model_path, tmp_path):
    engine, agent = _engine_and_agent(model_path, tmp_path)

    for row in engine.datasets():
        detail = engine.dataset(row["name"])
        answer = agent.call("get_dataset", {"name": row["name"]})
        assert answer.success == 1, answer.error
        head, *fields = answer.result.splitlines()
        assert f"source: {detail['source']}" in head and f"time: {detail['primary_time_dimension']}" in head
        assert fields == [f"- {field['name']}{' [time]' if field.get('is_time') else ''}" for field in detail["fields"]]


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
