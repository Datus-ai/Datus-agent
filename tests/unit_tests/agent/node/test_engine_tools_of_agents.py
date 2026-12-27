# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Which of the Dosi engine's tools each agent has: those of its groups, less what it is not granted."""

import json
import threading
from types import SimpleNamespace

import pytest

from datus.agent.node.node_factory import create_interactive_node, create_node_input
from datus.tools.func_tool.dosi_tools import DosiTools
from datus.tools.registry.dosi_catalog import DOSI_METRIC_GROUPS, dosi_tool_names
from tests.unit_tests.mock_llm_model import build_simple_response

ALL = "semantic_tools.*"
SCOPE = {"scoped_context": {"metrics": "Sales.revenue"}}
AGENTS = {
    "chat": DOSI_METRIC_GROUPS,
    "gen_sql": (*DOSI_METRIC_GROUPS, "compile"),
    "gen_visual_report": DOSI_METRIC_GROUPS,
    "gen_visual_dashboard": DOSI_METRIC_GROUPS,
}
#: What an engine tool that is not bounded by the granted metrics reads: rows, or the SQL for them.
OTHER_DATA = {"select_records", "compile_select"}

pytestmark = pytest.mark.usefixtures("mock_llm_create")


def engine_tools(node) -> set[str]:
    return {tool.name for tool in node.tools} & set(dosi_tool_names())


def build(config, name, **settings):
    config.agentic_nodes[name] = settings
    return create_interactive_node(None if name == "chat" else name, config, execution_mode="workflow")


@pytest.mark.parametrize("name", AGENTS)
def test_an_agent_has_the_tools_of_its_groups(real_agent_config, name):
    # The project has one model at most, so there is nothing to list models for.
    expected = set(dosi_tool_names(AGENTS[name])) - {"list_models"}
    node = build(real_agent_config, name, tools=ALL)
    assert engine_tools(node) == expected
    node._prepare_turn_tools()
    assert engine_tools(node) == expected


@pytest.mark.parametrize("tools", [ALL, f"{ALL},semantic_tools.select_records,semantic_tools.compile_select"])
@pytest.mark.parametrize("name", AGENTS)
def test_an_agent_granted_metrics_has_no_tool_that_reads_other_data(real_agent_config, name, tools):
    node = build(real_agent_config, name, tools=tools, **SCOPE)
    assert engine_tools(node) == set(dosi_tool_names(AGENTS[name])) - {"list_models"} - OTHER_DATA


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [{}, SCOPE["scoped_context"]], ids=["open", "metrics"])
async def test_a_configured_agent_has_the_tools_it_names(real_agent_config, scope):
    named = ["semantic_tools.query_metrics", "semantic_tools.select_records", "semantic_tools.describe_concept"]
    node = build(
        real_agent_config,
        "reader",
        node_class="configurable",
        tools=named,
        scoped_context={"datasource": real_agent_config.current_datasource, **scope},
    )
    node.input = create_node_input("What was the revenue?", node)
    try:
        await node._before_stream(SimpleNamespace(user_input=node.input))
        # The project has no ontology. Rows are not for an agent that is granted metrics.
        assert engine_tools(node) == ({"query_metrics"} if scope else {"query_metrics", "select_records"})
        query = next(tool for tool in node.tools if tool.name == "query_metrics")
        answer = await query.on_invoke_tool(None, json.dumps({"metrics": ["nothing"]}))
        assert answer["success"] == 0 and answer["result"] is None
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tools, expected",
    [
        (["query_metrics", "attribution_analyze"], {"query_metrics", "attribute_metrics", "attribute_dimensions"}),
        (["get_query_metrics_result"], set()),
    ],
)
async def test_a_configured_agent_starts_with_the_names_of_earlier_tools(real_agent_config, tools, expected):
    datasource = {"datasource": real_agent_config.current_datasource}
    node = build(real_agent_config, "reader", node_class="configurable", tools=tools, scoped_context=datasource)
    node.input = create_node_input("What was the revenue?", node)
    try:
        await node._before_stream(SimpleNamespace(user_input=node.input))
        assert {tool.name for tool in node.tools} == expected
    finally:
        await node.aclose()


@pytest.fixture
def scans(monkeypatch):
    """The threads that listed the engine's tools, which reads the files of the project."""
    threads = []
    offered = DosiTools._offered

    def recorded(self, groups):
        threads.append(threading.current_thread())
        return offered(self, groups)

    monkeypatch.setattr(DosiTools, "_offered", recorded)
    return threads


@pytest.mark.asyncio
async def test_a_turn_of_a_configured_agent_lists_the_engines_tools_once_per_refresh(real_agent_config, scans):
    node = build(
        real_agent_config,
        "reader",
        node_class="configurable",
        tools=["semantic_tools.query_metrics", "db_tools.list_tables", "semantic_tools.list_metrics"],
        scoped_context={"datasource": real_agent_config.current_datasource},
    )
    node.input = create_node_input("What was the revenue?", node)
    try:
        for _ in range(2):
            scans.clear()
            await node._before_stream(SimpleNamespace(user_input=node.input))
            assert [tool.name for tool in node.tools] == ["query_metrics", "list_tables", "list_metrics"]
            # Before the runtime prepares the turn, and after it.
            assert len(scans) == 2
            assert threading.main_thread() not in scans
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [*AGENTS, "ask_metrics"])
async def test_a_turn_lists_the_engines_tools_once_and_off_the_event_loop(
    real_agent_config, mock_llm_create, scans, name
):
    mock_llm_create.reset(responses=[build_simple_response("done")])
    node = build(real_agent_config, name, tools=f"{ALL},db_tools.*")
    node.input = create_node_input("What was the revenue?", node)
    scans.clear()
    async for _ in node.execute_stream():
        pass
    assert len(scans) == 1
    assert threading.main_thread() not in scans
