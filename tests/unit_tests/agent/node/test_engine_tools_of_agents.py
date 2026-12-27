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
from datus.tools.registry.dosi_catalog import DOSI_METRIC_GROUPS, dosi_tool_names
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tools, expected",
    [
        (["query_metrics", "attribution_analyze"], {"query_metrics", "attribute_metrics", "attribute_dimensions"}),
        (["get_query_metrics_result"], set()),
        (["list_metrics", "semantic_tools.verify_semantic_outputs"], {"list_metrics"}),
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


SAVED = "semantic_tools.verify_semantic_outputs"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [SAVED, "verify_semantic_outputs"])
async def test_an_agent_saved_as_a_modeling_one_keeps_the_checks_on_its_edits(real_agent_config, name):
    models = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
    models.mkdir(parents=True, exist_ok=True)
    model = models / "sales.yml"
    model.write_text("version: 0.3.0.dev0\nname: sales\ndatasets: []\n")
    tools = [name, "filesystem_tools.edit_file", "filesystem_tools.read_file"]
    node = build(real_agent_config, "editor", node_class="configurable", tools=tools, scoped_context=MODEL_FILES)
    node.input = create_node_input("Repair the model", node)
    try:
        await node._before_stream(SimpleNamespace(user_input=node.input))
        assert {tool.name for tool in node.tools} == {"edit_file", "read_file"}
        node.permission_manager.switch_profile("dangerous")
        path = str(model.relative_to(real_agent_config.project_root))
        edit = {"path": path, "old_string": "datasets: []", "new_string": "datasets: ["}
        answer = await node._call_host_tool("filesystem_tools.edit_file", edit)
        assert answer["success"] == 0, answer
        assert "datasets: []" in model.read_text()
        assert '<required_skill name="dosi-modeling">' in node._get_system_prompt()
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("saved", [True, False])
async def test_an_agent_saved_as_a_modeling_one_reads_the_database_only(real_agent_config, saved):
    tools = [*([SAVED] if saved else []), "db_tools.execute_sql"]
    datasource = {"datasource": real_agent_config.current_datasource}
    node = build(real_agent_config, "reader", node_class="configurable", tools=tools, scoped_context=datasource)
    node.input = create_node_input("Count the orders", node)
    try:
        await node._before_stream(SimpleNamespace(user_input=node.input))
        assert [tool.name for tool in node.tools] == ["execute_sql"]
        assert node.db_func_tool.read_only is saved
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings, expected",
    [
        (
            {"tools": ["upsert_osi_metrics", "read_file"], "skills": ["dosi-semantic-authoring"]},
            {"upsert_osi_metrics", "read_file"},
        ),
        ({"tools": ["verify_semantic_outputs", "submit_semantic_delivery"]}, {"submit_semantic_delivery"}),
    ],
    ids=["the skill", "the tool"],
)
async def test_a_saved_modeling_agent_starts(real_agent_config, settings, expected):
    scope = {"scoped_context": {**MODEL_FILES, "datasource": real_agent_config.current_datasource}}
    node = build(real_agent_config, "modeler", node_class="configurable", **settings, **scope)
    node.input = create_node_input("Add a metric", node)
    try:
        await node._before_stream(SimpleNamespace(user_input=node.input))
        assert {tool.name for tool in node.tools} == expected
        assert node._get_system_prompt().count('<required_skill name="dosi-modeling">') == 1
    finally:
        await node.aclose()
