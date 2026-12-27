# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""A replaced tool name in a sub-agent's ``tools`` list keeps its capability."""

import pytest

from datus.configuration import legacy_tool_names
from datus.configuration.agent_config import AgentConfig, NodeConfig
from datus.configuration.legacy_tool_names import expand_replaced_skills, expand_replaced_tools
from datus.schemas.agent_models import SubAgentConfig
from datus.schemas.agent_spec import AgentSpec

OLD = "semantic_tools.attribution_analyze"
NEW = "semantic_tools.attribute_metrics, semantic_tools.attribute_dimensions"


@pytest.fixture(autouse=True)
def _fresh_warnings():
    legacy_tool_names._reset_warnings_for_tests()
    yield
    legacy_tool_names._reset_warnings_for_tests()


@pytest.fixture
def warnings_logged(monkeypatch):
    messages = []
    monkeypatch.setattr(legacy_tool_names.logger, "warning", lambda message, *a, **k: messages.append(message))
    return messages


@pytest.mark.parametrize(
    "tools, expanded",
    [
        (OLD, NEW),
        (
            f"semantic_tools.query_metrics, {OLD}",
            "semantic_tools.query_metrics, semantic_tools.attribute_metrics, semantic_tools.attribute_dimensions",
        ),
        (
            [OLD, "db_tools.*"],
            ["semantic_tools.attribute_metrics", "semantic_tools.attribute_dimensions", "db_tools.*"],
        ),
        # Already listing a successor: no duplicate.
        (
            f"semantic_tools.attribute_metrics,{OLD}",
            "semantic_tools.attribute_metrics, semantic_tools.attribute_dimensions",
        ),
        # A list item may hold several names, and an entry that is not a name stays where it was.
        (
            [f"semantic_tools.query_metrics, {OLD}", None],
            [
                "semantic_tools.query_metrics",
                "semantic_tools.attribute_metrics",
                "semantic_tools.attribute_dimensions",
                None,
            ],
        ),
    ],
)
def test_old_name_becomes_its_successors(tools, expanded, warnings_logged):
    assert expand_replaced_tools("ask_sales", tools) == expanded
    assert warnings_logged == [
        "agentic_nodes.ask_sales.tools: `semantic_tools.attribution_analyze` has been replaced by "
        "`semantic_tools.attribute_metrics` and `semantic_tools.attribute_dimensions`; enabled for "
        "this run. Rename it in agent.yml — the old name stops working in the next release."
    ]


@pytest.mark.parametrize(
    "tools, expanded",
    [
        ("semantic_tools.validate_semantic", "semantic_tools.validate"),
        (
            ["semantic_tools.query_metrics", "semantic_tools.get_query_metrics_result"],
            ["semantic_tools.query_metrics"],
        ),
        (
            ["semantic_tools.verify_semantic_outputs", "db_tools.execute_sql"],
            ["db_tools.execute_sql"],
        ),
        # Without another name the list stays: an empty one would select the agent's defaults.
        ("semantic_tools.get_query_metrics_result", "semantic_tools.get_query_metrics_result"),
    ],
)
def test_the_names_before_the_engines_own_tools(tools, expanded, warnings_logged):
    assert expand_replaced_tools("ask_sales", tools) == expanded
    assert len(warnings_logged) == 1


@pytest.mark.parametrize(
    "tools, expanded",
    [
        (["semantic_tools.validate_semantic"], ["semantic_tools.validate"]),
        # Such an agent may name a tool without its category.
        (["validate_semantic"], ["semantic_tools.validate"]),
        (
            ["query_metrics", "attribution_analyze"],
            ["query_metrics", "semantic_tools.attribute_metrics", "semantic_tools.attribute_dimensions"],
        ),
        # The name of a tool that is gone stays, for the node to pass over: it says what the agent was.
        (["query_metrics", "get_query_metrics_result"], ["query_metrics", "get_query_metrics_result"]),
        (
            ["semantic_tools.verify_semantic_outputs", "read_file"],
            ["semantic_tools.verify_semantic_outputs", "read_file"],
        ),
    ],
)
def test_the_tools_of_a_configurable_agent_are_renamed(tools, expanded, tmp_path):
    config = AgentConfig(
        nodes={},
        models={},
        home=str(tmp_path / "h"),
        skip_init_dirs=True,
        agentic_nodes={"modeler": {"node_class": "configurable", "tools": tools}},
    )
    for spec in (
        AgentSpec(name="modeler", tools=tools),
        AgentSpec.from_node_config("modeler", config.sub_agent_config("modeler")),
    ):
        assert spec.tools == expanded


@pytest.mark.parametrize("node_class", ["configurable", "semantic_modeling"])
@pytest.mark.parametrize("skills", ["dosi-semantic-authoring, sales-*", ["dosi-semantic-authoring", "sales-*"]])
def test_a_replaced_skill_is_renamed_as_a_tool_is(node_class, skills, tmp_path, warnings_logged):
    config = AgentConfig(
        nodes={},
        models={},
        home=str(tmp_path / "h"),
        skip_init_dirs=True,
        agentic_nodes={"modeler": {"node_class": node_class, "skills": skills}},
    )
    expected = "dosi-modeling, sales-*" if isinstance(skills, str) else ["dosi-modeling", "sales-*"]
    assert config.sub_agent_config("modeler")["skills"] == expected
    assert expand_replaced_skills("modeler", "dosi-query") == "dosi-query"
    assert warnings_logged == [
        "agentic_nodes.modeler.skills: `dosi-semantic-authoring` has been replaced by `dosi-modeling`; enabled for "
        "this run. Rename it in agent.yml — the old name stops working in the next release."
    ]


@pytest.mark.parametrize("configurable, advice", [(True, "list_existing_osi_semantic_models"), (False, "Remove it.")])
def test_the_warning_of_a_tool_that_made_an_agent_a_modeling_one_says_how_to_keep_that(
    configurable, advice, warnings_logged
):
    expand_replaced_tools(
        "modeler", ["semantic_tools.verify_semantic_outputs", "db_tools.*"], configurable=configurable
    )
    assert len(warnings_logged) == 1 and advice in warnings_logged[0]


@pytest.mark.parametrize(
    "tools", ["semantic_tools.*", "semantic_tools", "db_tools.*, semantic_tools.query_metrics", "", None, 3]
)
def test_other_lists_are_left_as_they_are(tools, warnings_logged):
    assert expand_replaced_tools("chat", tools) is tools
    assert warnings_logged == []


def test_one_warning_per_sub_agent_per_process(warnings_logged):
    for _ in range(3):
        expand_replaced_tools("ask_sales", OLD)
    expand_replaced_tools("ask_finance", OLD)

    assert len(warnings_logged) == 2
    assert "agentic_nodes.ask_sales.tools" in warnings_logged[0]
    assert "agentic_nodes.ask_finance.tools" in warnings_logged[1]


def test_agent_yml_sub_agents_are_expanded_on_load(tmp_path, warnings_logged):
    config = AgentConfig(
        nodes={"test": NodeConfig(model="test-model", input=None)},
        home=str(tmp_path / "h"),
        target="mock",
        models={"mock": {"type": "openai", "api_key": "k", "model": "m"}},
        skip_init_dirs=True,
        agentic_nodes={
            "ask_sales": {"node_class": "ask_metrics", "tools": f"semantic_tools.query_metrics, {OLD}"},
            "chat_plain": {"tools": "semantic_tools.*"},
        },
    )

    assert config.sub_agent_config("ask_sales")["tools"] == (
        "semantic_tools.query_metrics, semantic_tools.attribute_metrics, semantic_tools.attribute_dimensions"
    )
    assert config.sub_agent_config("chat_plain")["tools"] == "semantic_tools.*"
    assert len(warnings_logged) == 1


def test_sub_agent_config_from_the_api_is_expanded(warnings_logged):
    config = SubAgentConfig(system_prompt="ask_sales", tools=[OLD, "semantic_tools.get_metric"])

    assert (
        config.tools == "semantic_tools.attribute_metrics,semantic_tools.attribute_dimensions,semantic_tools.get_metric"
    )
    assert "agentic_nodes.ask_sales.tools" in warnings_logged[0]


def test_sub_agent_config_splits_a_list_item_of_several_names(warnings_logged):
    config = SubAgentConfig(system_prompt="ask_sales", tools=[f"semantic_tools.query_metrics, {OLD}"])

    assert config.tools == (
        "semantic_tools.query_metrics,semantic_tools.attribute_metrics,semantic_tools.attribute_dimensions"
    )


@pytest.mark.parametrize("pattern", ["attribution_analyze", "attribution_*"])
def test_a_rule_written_for_the_old_name_applies_to_its_successors(pattern):
    from datus.tools.permission.permission_config import PermissionConfig, PermissionLevel, PermissionRule
    from datus.tools.permission.permission_manager import PermissionManager

    deny = PermissionRule(tool="semantic_tools", pattern=pattern, permission=PermissionLevel.DENY)
    for successor in ("attribute_metrics", "attribute_dimensions"):
        assert deny.matches("semantic_tools", successor)
    assert not deny.matches("semantic_tools", "query_metrics")
    assert not deny.matches("db_tools", "attribute_metrics")

    skill = PermissionRule(tool="skills", pattern="dosi-semantic-*", permission=PermissionLevel.DENY)
    assert skill.matches("skills", "dosi-modeling") and not skill.matches("skills", "dosi-query")

    config = PermissionConfig(
        default_permission=PermissionLevel.ALLOW,
        rules=[PermissionRule(tool="semantic_tools", pattern="*", permission=PermissionLevel.ALLOW), deny],
    )
    manager = PermissionManager(global_config=config)
    assert manager.check_permission("semantic_tools", "attribute_dimensions", "chat") == PermissionLevel.DENY
    assert manager.check_permission("semantic_tools", "query_metrics", "chat") == PermissionLevel.ALLOW
