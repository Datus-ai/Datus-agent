# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""An agent's ontology tools over the aviation fixture: the installed engine, the project's
ontology directory and a real database.

Flights reach airports through two roles (origin / destination) and again through their
route, and alert status is a closed value set: each case is a question the ontology
answers and the model alone does not.
"""

from __future__ import annotations

import csv
import io
import shutil
from pathlib import Path
from unittest.mock import patch

import duckdb
import pytest

from datus.configuration.agent_config import AgentConfig, NodeConfig
from datus.tools.func_tool.semantic_tools import SemanticTools
from datus.tools.semantic_tools.dosi.engine import (
    binding_supports_mapping_documents,
    binding_supports_ontology,
)

pytestmark = [pytest.mark.acceptance, pytest.mark.nightly]

FIXTURE_ROOT = Path(__file__).parents[2] / "data" / "semantic_models"
MODEL_PATH = FIXTURE_ROOT / "aviation" / "aviation.yaml"
SEED_PATH = FIXTURE_ROOT / "aviation" / "seed.sql"
# The project layout: a flat ontology directory beside semantic_models/,
# holding the ontology and an apache/ossie#458 mapping document whose
# semantic_model_ref.iri names ../semantic_models/aviation/aviation.yaml.
ONTOLOGY_DIR = Path(__file__).parents[2] / "data" / "ontology"

# What an agent that answers from the ontology is given.
ONTOLOGY_GROUPS = ("browse", "ontology", "query")

requires_ontology_binding = pytest.mark.skipif(
    not binding_supports_ontology(),
    reason="installed dosi-engine binding has no Engine.describe/paths",
)


@pytest.fixture
def agent_config(tmp_path) -> AgentConfig:
    """The aviation datasource with its model, and the project ontology directory mapping onto it."""
    if not binding_supports_mapping_documents():
        pytest.skip("installed dosi-engine binding cannot load mapping documents")
    database = tmp_path / "aviation.duckdb"
    with duckdb.connect(str(database)) as connection:
        connection.execute(SEED_PATH.read_text(encoding="utf-8"))

    config = AgentConfig(
        nodes={"semantic": NodeConfig(model="mock", input=None)},
        home=str(tmp_path / "home"),
        project_name="dosi_ontology_acceptance",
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
        services={"datasources": {"aviation": {"type": "duckdb", "uri": str(database), "default": True}}},
    )
    config.current_datasource = "aviation"
    shutil.copy(MODEL_PATH, config.path_manager.semantic_model_path("aviation") / "aviation.yaml")
    shutil.copytree(ONTOLOGY_DIR, config.path_manager.ontology_dir)
    return config


def _tools(config: AgentConfig, **kwargs) -> SemanticTools:
    # Ontology and metric queries do not use MetricRAG; replacing that storage
    # dependency keeps the suite on the real binding and SQL execution.
    with patch("datus.tools.func_tool.semantic_tools.MetricRAG"):
        return SemanticTools(agent_config=config, **kwargs)


@pytest.fixture
def ontology_tools(agent_config) -> SemanticTools:
    tool = _tools(agent_config, tool_groups=ONTOLOGY_GROUPS)
    assert type(tool.runtime).__module__ == "datus.tools.semantic_tools.dosi.runtime"
    return tool


def _ask(tools: SemanticTools, tool: str, /, **arguments):
    return tools.engine_tools().call(tool, arguments)


def _rows(result) -> list[list[str]]:
    """The rows of an answer: what follows the blank line after its notes, without the header."""
    assert result.success == 1, result.error
    table = result.result.split("\n\n", 1)[1]
    return list(csv.reader(io.StringIO(table)))[1:]


class TestLoading:
    def test_ontology_loads_beside_the_model(self, ontology_tools):
        runtime = ontology_tools.runtime
        assert runtime.has_ontology()
        [graph] = runtime_lineage(runtime)
        assert graph["ontology"]["name"] == "Aviation"

    def test_other_agents_do_not_load_the_ontology(self, agent_config):
        runtime = _tools(agent_config).runtime
        assert not runtime.has_ontology()
        [graph] = runtime_lineage(runtime)
        assert "ontology" not in graph or not graph["ontology"]

    def test_concept_tools_are_for_the_agents_that_read_the_ontology(self, agent_config, ontology_tools):
        concept_tools = {"describe_concept", "find_concept_paths"}
        assert concept_tools <= {tool.name for tool in ontology_tools.available_tools()}
        others = _tools(agent_config)
        assert not concept_tools & {tool.name for tool in others.available_tools()}
        by_path = _ask(
            others, "query_metrics", metrics=["delayed_flights"], group_by=["Delay.flight.departs_from.code"]
        )
        assert by_path.success == 0

    def test_dataset_spelled_metric_query_is_unchanged(self, ontology_tools):
        result = _ask(ontology_tools, "query_metrics", metrics=["total_delay_minutes"], group_by=["carriers.iata_code"])
        assert {code: int(minutes) for code, minutes in _rows(result)} == {"SK": 264, "UA": 84}


def runtime_lineage(runtime):
    from datus.utils.async_utils import run_async

    return run_async(runtime.lineage_graph())


@requires_ontology_binding
class TestOntologyAnswers:
    def test_catalog_names_the_concepts(self, ontology_tools):
        catalog = _ask(ontology_tools, "describe_concept")
        assert catalog.success == 1, catalog.error
        names = {line.split(":", 1)[0] for line in catalog.result.splitlines()}
        assert {"Airport", "Flight", "FlightAlert", "Delay"} <= names

    def test_concept_detail_carries_closed_value_sets(self, ontology_tools):
        alert = _ask(ontology_tools, "describe_concept", name="FlightAlert")
        assert alert.success == 1, alert.error
        lines = alert.result.splitlines()
        assert "- FlightAlert.status: OPEN, RESOLVED" in lines
        assert "- FlightAlert.priority: P0, P1, P2, P3" in lines

    def test_unknown_concept_is_a_structured_rejection(self, ontology_tools):
        unknown = _ask(ontology_tools, "describe_concept", name="FlightAlerts")
        assert unknown.success == 0
        code, message, fix = unknown.error.splitlines()
        assert code == "error unknown_concept"
        assert "FlightAlerts" in message
        assert fix == "fix: use one of: Flight, FlightAlert"

    def test_four_paths_to_an_airport_are_two_meanings(self, ontology_tools):
        lines = _ask(ontology_tools, "find_concept_paths", **{"from": "Flight", "to": "Airport"}).result.splitlines()
        assert {line.split(" ", 1)[0] for line in lines if line.startswith("Flight.")} == {
            "Flight.arrives_at",
            "Flight.departs_from",
            "Flight.follows_route.destination",
            "Flight.follows_route.origin",
        }
        assert sum(line.startswith("same: ") for line in lines) == 2

    def test_a_guessed_literal_is_refused_with_the_allowed_values(self, ontology_tools):
        rows = {"from": "FlightAlert", "fields": ["FlightAlert.id"], "where_sql": "FlightAlert.status = 'unresolved'"}
        result = _ask(ontology_tools, "select_records", **rows)
        assert result.success == 0
        assert "OPEN" in result.error and "RESOLVED" in result.error

    def test_records_two_hops_out_by_role(self, ontology_tools):
        rows = {
            "from": "FlightAlert",
            "fields": ["FlightAlert.id AS alert", "FlightAlert.flight.arrives_at.name"],
            "where_sql": (
                "FlightAlert.status = 'OPEN' AND FlightAlert.priority = 'P1' "
                "AND FlightAlert.flight.arrives_at.code = 'JFK'"
            ),
            "order_by": ["alert"],
        }
        assert [row[0] for row in _rows(_ask(ontology_tools, "select_records", **rows))] == ["A007", "A011"]

    def test_the_role_changes_the_answer(self, ontology_tools):
        def by_airport(path):
            result = _ask(ontology_tools, "query_metrics", metrics=["delayed_flights"], group_by=[path])
            return {code: int(flights) for code, flights in _rows(result)}

        assert by_airport("Delay.flight.arrives_at.code") == {"LAX": 3, "JFK": 2, "SFO": 2, "SEA": 1}
        assert by_airport("Delay.flight.departs_from.code") == {"SFO": 6, "LAS": 1, "JFK": 1}


# ---------------------------------------------------------------- one-file layout

MINI_INLINE_DIR = Path(__file__).parents[2] / "data" / "ontology_inline"


@pytest.fixture
def inline_tools(tmp_path) -> SemanticTools:
    """A datasource whose only model is the one inline in a mapping document:
    `semantic_models/mini/` holds nothing, the ontology dir one file."""
    database = tmp_path / "mini.duckdb"
    with duckdb.connect(str(database)) as connection:
        connection.execute((MINI_INLINE_DIR / "seed.sql").read_text(encoding="utf-8"))
    config = AgentConfig(
        nodes={"semantic": NodeConfig(model="mock", input=None)},
        home=str(tmp_path / "home"),
        project_name="dosi_inline_mapping",
        project_root=str(tmp_path / "workspace"),
        target="mock",
        models={"mock": {"type": "openai", "api_key": "unused", "model": "unused", "base_url": "http://127.0.0.1:1"}},
        services={"datasources": {"mini": {"type": "duckdb", "uri": str(database), "default": True}}},
    )
    config.current_datasource = "mini"
    ontology_dir = config.path_manager.ontology_dir
    ontology_dir.mkdir(parents=True)
    shutil.copy(MINI_INLINE_DIR / "mini-flights.mapping.yaml", ontology_dir / "mini-flights.mapping.yaml")
    return _tools(config, tool_groups=ONTOLOGY_GROUPS)


@requires_ontology_binding
@pytest.mark.skipif(
    not binding_supports_mapping_documents(),
    reason="installed dosi-engine binding cannot load mapping documents",
)
class TestInlineMapping:
    def test_the_mapping_alone_is_the_ontology_and_the_model(self, inline_tools):
        runtime = inline_tools.runtime
        assert runtime.has_ontology()
        [info] = runtime.ontology_info()
        assert info["name"] == "MiniFlights"
        assert info["mappings"] == ["mini_flights_mapping"]

    @pytest.mark.parametrize("groups", [ONTOLOGY_GROUPS, ("browse", "query")], ids=["ontology", "metrics"])
    def test_an_agent_asks_the_model_in_the_mapping(self, inline_tools, groups):
        tools = _tools(inline_tools.agent_config, tool_groups=groups)
        offered = {tool.name for tool in tools.available_tools()}
        assert {"list_metrics", "query_metrics"} <= offered
        assert ("describe_concept" in offered) == ("ontology" in groups)
        answer = tools.engine_tools().call(
            "query_metrics",
            {"metrics": ["airport_average_departure_delay"], "group_by": ["Flight.departs_from.code"]},
        )
        assert {code: float(delay) for code, delay in _rows(answer)} == {"ATL": 16, "DCA": 20, "ORD": 30, "SFO": 32}
