# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Which of the Dosi engine's tools each agent has: those of its groups, less what it is not granted."""

import json
import threading
from types import SimpleNamespace

import pytest

from datus.agent.node.node_factory import create_interactive_node, create_node_input
from datus.prompts.skill_contract import SKILL_CONTRACT
from datus.schemas.action_history import ActionStatus
from datus.tools.func_tool.dosi_tools import DosiTools
from datus.tools.registry.dosi_catalog import DOSI_METRIC_GROUPS, dosi_tool_names, dosi_tools
from tests.unit_tests.mock_llm_model import build_simple_response
from tests.unit_tests.prompts.test_tool_routing_prompt_contracts import _add_ontology as add_ontology

ALL = "semantic_tools.*"
SCOPE = {"scoped_context": {"metrics": "Sales.revenue"}}
MODEL_FILES = {"project_files": ["subject/semantic_models/**"]}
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


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["ask_metrics", "ontology_analyst"])
async def test_a_turn_under_another_scope_lists_the_engines_tools_once_and_off_the_event_loop(
    real_agent_config, mock_llm_create, scans, name
):
    """The configuration names each tool, and the host narrows the agent's scope between turns."""
    if name == "ontology_analyst":
        add_ontology(real_agent_config)
    mock_llm_create.reset(responses=[build_simple_response("done"), build_simple_response("done")])
    node = build(real_agent_config, name)
    node.input = create_node_input("What was the revenue?", node)
    first = [tool.name for tool in node.tools]
    before = node.semantic_tools
    datasource = real_agent_config.current_datasource
    real_agent_config.agentic_nodes[name]["scoped_context"] = {"tables_by_datasource": {datasource: "main.orders"}}
    scans.clear()
    async for action in node.execute_stream():
        last = action
    assert last.status == ActionStatus.SUCCESS, last.output
    assert len(scans) == 1
    assert threading.main_thread() not in scans
    assert node.semantic_tools is not before
    mounted = [tool.name for tool in node.tools]
    # The rows of a table are for no agent that is granted tables. The rest keeps its order.
    assert [tool for tool in mounted if tool in first] == [tool for tool in first if tool != "select_records"]
    assert node.tool_registry.get("query_metrics") == "semantic_tools"


@pytest.mark.parametrize("name", ["ask_metrics", "ontology_analyst"])
def test_an_agent_is_built_with_one_listing_of_the_engines_tools(real_agent_config, scans, name):
    build(real_agent_config, name)
    assert len(scans) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, settings, unmounted",
    [
        ("ask_metrics", {}, {"select_records"}),
        ("ask_metrics", {"tools": "semantic_tools.query_metrics,semantic_tools.attribute_metrics"}, {"get_metric"}),
        ("ontology_analyst", {}, {"compile_metrics"}),
        ("chat", {}, set()),
        ("gen_sql", {}, set()),
        ("modeler", {"node_class": "configurable", "tools": ["upsert_osi_metrics"]}, {"validate"}),
        ("reader", {"node_class": "configurable", "tools": ["read_file"], "skills": ["dosi-query"]}, set()),
    ],
    ids=["metrics", "metrics, two tools", "ontology", "chat", "sql", "modeling", "named skill"],
)
async def test_the_prompt_says_what_to_do_about_a_tool_that_only_a_skill_names(
    real_agent_config, name, settings, unmounted
):
    if name == "ontology_analyst":
        add_ontology(real_agent_config)
    if "node_class" in settings:
        scope = {**MODEL_FILES, "datasource": real_agent_config.current_datasource}
        settings = {**settings, "scoped_context": scope}
    node = build(real_agent_config, name, **settings)
    node.input = create_node_input("What was the revenue?", node)
    try:
        await node._before_stream(SimpleNamespace(user_input=node.input))
        node._prepare_turn_tools()
        prompt = node._get_system_prompt()
        assert prompt.count(SKILL_CONTRACT) == 1
        assert prompt.index(SKILL_CONTRACT) > max(
            prompt.rfind("</required_skill>"), prompt.rfind("</available_skills>")
        )
        named = {tool for tool in dosi_tool_names() if f"`{tool}`" in prompt}
        assert unmounted <= named - {tool.name for tool in node.tools}
    finally:
        await node.aclose()


@pytest.mark.parametrize(
    "name",
    [
        "chat",
        "analytics_explorer",
        "analytics_builder",
        "ask_metrics",
        "ontology_analyst",
        "gen_sql",
        "semantic_modeling",
        "decision_analysis",
    ],
)
@pytest.mark.asyncio
async def test_agents_can_read_their_skill_references(real_agent_config, name):
    if name in {"ontology_analyst", "analytics_explorer", "analytics_builder"}:
        add_ontology(real_agent_config)
    node = build(real_agent_config, name)
    if name == "decision_analysis":
        node.input = create_node_input("Inspect the decision", node)
        await node._before_stream(SimpleNamespace(user_input=node.input))
    mounted = {tool.name for tool in node.tools}
    await node.aclose()
    expected = {
        "chat": {"browse", "query", "attribution"},
        "analytics_explorer": {"browse", "query", "attribution", "ontology"},
        "analytics_builder": {"browse", "query", "attribution", "ontology"},
        "ontology_analyst": {"browse", "query", "attribution", "ontology"},
        "ask_metrics": {"browse", "query", "attribution"},
        "gen_sql": {"browse", "query", "attribution", "compile"},
        "semantic_modeling": {"browse", "query", "compile", "modeling", "materialization"},
        "decision_analysis": {"browse", "query"},
    }
    groups = {dosi_tools()[tool].group for tool in mounted & dosi_tools().keys()}
    assert groups == expected[name]

    assert "read_file" in mounted
    assert ("dosi-modeling" in node._get_required_skills()) == (name == "semantic_modeling")
    assert ("dosi-decision" in node._get_required_skills()) == (name == "decision_analysis")


def test_required_skill_cannot_expand_host_scope(real_agent_config, monkeypatch):
    from datus.utils.exceptions import DatusException

    node = build(real_agent_config, "chat")
    monkeypatch.setattr(type(node), "REQUIRED_SKILLS", "dosi-modeling")
    with pytest.raises(DatusException, match="dosi-modeling"):
        node._required_skill_context()
