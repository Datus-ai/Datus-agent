# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""A metric that does not compile, as the metric preview reads it from the bundled engine."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.acceptance, pytest.mark.nightly]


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
