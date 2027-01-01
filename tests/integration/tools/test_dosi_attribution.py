# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Real Agent tool -> bundled Dosi engine -> DuckDB attribution coverage."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import duckdb
import pytest

from datus.configuration.agent_config import AgentConfig, NodeConfig
from datus.tools.func_tool.semantic_tools import SemanticTools

pytestmark = [pytest.mark.acceptance, pytest.mark.nightly]

FIXTURE_DIR = Path(__file__).parents[2] / "data" / "semantic_models" / "attribution"
MODEL_PATH = FIXTURE_DIR / "model.yaml"
SEED_PATH = FIXTURE_DIR / "seed.sql"


@pytest.fixture
def attribution_tool(tmp_path) -> SemanticTools:
    database = tmp_path / "attribution.duckdb"
    with duckdb.connect(str(database)) as connection:
        connection.execute(SEED_PATH.read_text(encoding="utf-8"))

    config = AgentConfig(
        nodes={"semantic": NodeConfig(model="mock", input=None)},
        home=str(tmp_path / "home"),
        project_name="dosi_attribution_acceptance",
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
                "attribution": {
                    "type": "duckdb",
                    "uri": str(database),
                    "default": True,
                }
            },
        },
    )
    config.current_datasource = "attribution"
    model = config.path_manager.semantic_model_path("attribution") / "model.yaml"
    model.write_bytes(MODEL_PATH.read_bytes())

    # Attribution does not use MetricRAG. Replacing that unrelated storage
    # dependency keeps this integration test focused on the real semantic
    # engine binding, SQL execution, and Agent tool contract.
    with patch("datus.tools.func_tool.semantic_tools.MetricRAG"):
        tool = SemanticTools(agent_config=config)

    assert type(tool.runtime).__module__ == "datus.tools.semantic_tools.dosi.runtime"
    return tool


JANUARY = {"start": "2024-01-01", "end": "2024-02-01"}
FEBRUARY = {"start": "2024-02-01", "end": "2024-03-01"}


def _explain(tools: SemanticTools, tool: str, metric: str, **arguments):
    periods = {"baseline": JANUARY, "current": FEBRUARY}
    return tools.engine_tools().call(tool, {"metric": metric, **periods, **arguments})


def _tree(result) -> list[str]:
    """The lines after the status and what is noted under it."""
    assert result.success == 1, result.error
    return result.result.split("\n\n", 1)[1].splitlines()


def test_a_change_by_formula_and_by_group(attribution_tool):
    assert _tree(_explain(attribution_tool, "attribute_metrics", "net")) == [
        "net | 120 → 140 | +20 (100.0%)",
        "  x_total | 150 → 230 | +80 (400.0%)",
        "  (SUM(y)) | 30 → 90 | -60 (-300.0%)",
    ]
    assert _tree(_explain(attribution_tool, "attribute_dimensions", "net", dimensions=["ledger.cat"])) == [
        "net by ledger.cat | 120 → 140 | change +20",
        "- a | 80 → 120 | +40 (200.0%)",
        "- b | 40 → 20 | -20 (-100.0%)",
    ]


def test_a_ratio_splits_its_change_between_groups_whose_own_value_did_not_move(attribution_tool):
    formula = _explain(attribution_tool, "attribute_metrics", "avg_x")
    assert formula.result.splitlines()[0] == "status complete"
    assert _tree(formula) == [
        "avg_x | 75 → 76.6667 | +1.66667 (100.0%)",
    ]
    # a's average stayed at 100 but its weight grew: its effect is not its own change.
    groups = _explain(attribution_tool, "attribute_dimensions", "avg_x", dimensions=["ledger.cat"])
    assert groups.result.splitlines()[0] == "status complete"
    assert _tree(groups) == [
        "avg_x by ledger.cat | 75 → 76.6667 | change +1.66667",
        "- a | 100 → 100 | +10 (600.0%)",
        "- b | 50 → 30 | -8.33333 (-500.0%)",
    ]


def test_filters_and_parameters_reach_the_engine(attribution_tool):
    filtered = _explain(
        attribution_tool,
        "attribute_metrics",
        "x_total",
        where_sql="(ledger.x > 90 OR ledger.y = 10) AND ledger.cat = 'a'",
    )
    assert _tree(filtered) == ["x_total | 100 → 120 | +20 (100.0%)"]
    periods = {
        "baseline": {"start": "2024-11-01", "end": "2024-12-01"},
        "current": {"start": "2024-12-01", "end": "2025-01-01"},
    }
    bound = _explain(
        attribution_tool,
        "attribute_dimensions",
        "x_above",
        dimensions=["ledger.cat"],
        top_groups=1,
        params={"t": 100},
        **periods,
    )
    assert bound.success == 0
    assert "invalid_arguments" in bound.error and "params" in bound.error


def test_what_the_engine_cannot_explain_is_its_own_answer(attribution_tool):
    # The groups of a distinct count add up only over what the field it counts determines.
    unsupported = _explain(attribution_tool, "attribute_dimensions", "unique_categories", dimensions=["ledger.x"])
    assert unsupported.success == 1 and unsupported.result.startswith("status unsupported\n")
    unknown = _explain(attribution_tool, "attribute_metrics", "nett")
    assert unknown.success == 0 and unknown.error.startswith("error unknown_metric\n")
