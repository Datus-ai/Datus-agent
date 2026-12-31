"""Project decisions share the same direct and delegated node contract."""

from pathlib import Path
from types import SimpleNamespace

import dosi_engine.skills
import pytest

from datus.agent.node.node_factory import create_interactive_node, create_node_input
from datus.configuration.scoped_context_overrides import effective_subagent
from datus.schemas.action_history import ActionStatus
from datus.tools.decision_files import DecisionFiles
from datus.tools.func_tool.sub_agent_task_tool import SubAgentTaskTool
from tests.unit_tests.mock_llm_model import MockLLMResponse, MockToolCall


@pytest.mark.asyncio
@pytest.mark.parametrize("delegated", [True, False])
@pytest.mark.parametrize("denied", [True, False], ids=["denied", "not-configured"])
async def test_project_root_does_not_grant_editor_tools(real_agent_config, delegated, denied):
    if denied:
        real_agent_config.decision_file_host = lambda scope: None
    node = (
        SubAgentTaskTool(real_agent_config)._create_node("decision_analysis")
        if delegated
        else create_interactive_node("decision_analysis", real_agent_config)
    )
    try:
        names = {tool.name for tool in node._tool_set.select(node.spec.tools)}
        assert names.isdisjoint({"start_new_decision", "read_decision", "save_decision", "preview_decision"})
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("delegated", [True, False])
async def test_project_file_host_follows_execution_scope(real_agent_config, delegated):
    config = real_agent_config
    seen = []

    def host(scope):
        seen.append(scope)
        return DecisionFiles.for_local(scope)

    config.decision_file_host = host
    if delegated:
        node = SubAgentTaskTool(config)._create_node("decision_analysis")
    else:
        node = create_interactive_node("decision_analysis", config)
    try:
        tools = node._tool_set.select(node.spec.tools)
        assert {"start_new_decision", "read_decision", "save_decision", "preview_decision"} <= {
            tool.name for tool in tools
        }
        assert seen[-1].allows_file(seen[-1].root / "decisions/reorder/manifest.json")
        assert not seen[-1].allows_file(seen[-1].root / ".datus/config.yml")
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(("request_language", "locale"), [(None, "zh-CN"), ("ja", "ja")])
async def test_system_prompt_separates_replies_from_saved_label_values(real_agent_config, request_language, locale):
    real_agent_config.language = "zh-CN"
    if request_language:
        real_agent_config._request_language = request_language
    real_agent_config.decision_file_host = DecisionFiles.for_local
    node = create_interactive_node("decision_analysis", real_agent_config)
    try:
        instructions, response_language = node._get_system_prompt().split("# Response Language")
        assert "empty sample keys never mean all subjects" in instructions
        assert "without requiring database IDs" in instructions
        assert "read_decision with decision_name" in instructions
        assert "skip the new-decision interview" in instructions
        assert "unique exact match" in instructions
        assert "original trial date, raw parameters and fileDigest" in instructions
        assert "directive for replies, explanatory prose" in instructions
        assert "saved label values in the locale specified by save_decision" in instructions
        assert "Chinese (zh-CN)" in response_language
        assert (
            "For `save_decision` only, write saved label values in the locale specified by the tool"
            in response_language
        )
        tools = node._tool_set.select(node.spec.tools)
        save_tool = next(tool for tool in tools if tool.name == "save_decision")
        assert f"locale {locale!r}" in save_tool.description
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("delegated", [False, True])
async def test_subject_only_decision_keeps_tables_denied(real_agent_config, delegated):
    config = real_agent_config
    source = config.current_datasource
    subjects = {source: [{"kind": "metric", "path": ["Finance", "Revenue"]}]}
    config.agentic_nodes["decision_analysis"] = {
        "scoped_context": {"tables_by_datasource": {source: ""}, "subjects_by_datasource": subjects}
    }
    if delegated:
        task = SubAgentTaskTool(config)
        task.set_parent_node(SimpleNamespace(node_config={"scoped_context": {"tables_by_datasource": {source: "*"}}}))
        with effective_subagent("decision_analysis", task._resolve_effective_sub_agent_config("decision_analysis")):
            node = task._create_node("decision_analysis")
    else:
        node = create_interactive_node("decision_analysis", config)
    try:
        scope = node.execution_scope.effective
        assert scope.subjects_by_datasource[source][0].path == ["Finance", "Revenue"]
        assert scope.tables_by_datasource == {source: ""}
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("child_tables,parent_tables", [("schools", "*"), ("*", "schools")])
async def test_delegated_decision_intersects_parent_and_child(real_agent_config, child_tables, parent_tables):
    config = real_agent_config
    source = config.current_datasource
    config.services.datasources["other"] = config.current_db_config()
    config.agentic_nodes["decision_analysis"] = {
        "scoped_context": {
            "datasource": source,
            "tables_by_datasource": {source: child_tables},
            "project_files": ["decisions/reorder/**", "decisions/child/**"],
        }
    }
    parent = {
        "datasource": "other",
        "tables_by_datasource": {"other": "*", source: parent_tables},
        "project_files": ["decisions/reorder/**", "decisions/parent/**"],
    }
    task = SubAgentTaskTool(config)
    task.set_parent_node(SimpleNamespace(node_config={"scoped_context": parent}))
    with effective_subagent("decision_analysis", task._resolve_effective_sub_agent_config("decision_analysis")):
        node = task._create_node("decision_analysis")
        try:
            scope = node.execution_scope
            assert scope.allows_file(scope.root / "decisions/reorder/manifest.json")
            for name in ("parent", "child"):
                assert not scope.allows_file(scope.root / "decisions" / name / "manifest.json")
            assert scope.effective.datasource == source
            assert scope.effective.tables_by_datasource == {source: "schools"}
        finally:
            await node.aclose()


@pytest.mark.asyncio
async def test_decision_task_routes_only_the_authorized_target(real_agent_config):
    config = real_agent_config
    original = config.current_datasource
    config.services.datasources["shop"] = config.current_db_config()
    task = SubAgentTaskTool(config)
    parent = {"tables_by_datasource": {original: "*", "shop": "orders"}, "datasource": original}
    task.set_parent_node(SimpleNamespace(node_config={"scoped_context": parent}))
    effective = task._resolve_effective_sub_agent_config("decision_analysis", decision_datasource="shop")
    with effective_subagent("decision_analysis", effective):
        node = task._create_node("decision_analysis")
        try:
            node._tool_set.select(node.spec.tools)
            assert node.execution_scope.effective.tables_by_datasource == {"shop": "orders"}
            assert node.semantic_tools._for_datasource("shop")._query_datasource() == "shop"
            assert config.current_datasource == original
            assert original in config.services.datasources
        finally:
            await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("restricted", ["parent", "child"])
async def test_decision_task_rejects_out_of_scope_source(real_agent_config, restricted):
    config = real_agent_config
    config.services.datasources["other"] = config.current_db_config()
    task = SubAgentTaskTool(config)
    bound = {"scoped_context": {"datasource": config.current_datasource}}
    if restricted == "parent":
        task.set_parent_node(SimpleNamespace(node_config=bound))
    else:
        config.agentic_nodes["decision_analysis"] = bound
    result = await task.task(type="decision_analysis", prompt="test", decision_datasource="other")
    assert not result.success
    assert "outside" in result.error


@pytest.mark.asyncio
@pytest.mark.parametrize("class_key", ["node_class", "type"])
async def test_scoped_decision_alias_checks_target_before_parent_scope(real_agent_config, class_key):
    config = real_agent_config
    config.services.datasources["shop"] = config.current_db_config()
    scope = {"tables_by_datasource": {"shop": "orders"}}
    config.agentic_nodes["pricing"] = {class_key: "decision_analysis", "scoped_context": scope}
    config.agentic_nodes["other_sql"] = {class_key: "gen_sql", "scoped_context": scope}
    task = SubAgentTaskTool(config, allowed_subagents=["pricing", "other_sql"])
    task.set_parent_node(SimpleNamespace(node_config={"scoped_context": {"datasource": config.current_datasource}}))

    result = await task.task(type="pricing", prompt="test", decision_datasource="shop")
    assert not result.success and "outside" in result.error
    assert task._get_available_types(decision_datasource="shop") == ["pricing"]
    assert task._get_available_types() == []
    blocked = SubAgentTaskTool(config, allowed_subagents=["explore"])
    result = await blocked.task(type="pricing", prompt="test", decision_datasource="shop")
    assert not result.success and "disallowed" in result.error


@pytest.mark.asyncio
@pytest.mark.parametrize("class_key", ["node_class", "type"])
async def test_decision_alias_discovery_precedes_target_selection(real_agent_config, class_key):
    config = real_agent_config
    config.services.datasources["shop"] = config.current_db_config()
    config.services.datasources["private"] = config.current_db_config()
    scope = {"tables_by_datasource": {"shop": "orders"}}
    config.agentic_nodes["pricing"] = {class_key: "decision_analysis", "scoped_context": scope}
    config.agentic_nodes["other_sql"] = {class_key: "gen_sql", "scoped_context": scope}
    config.agentic_nodes["restricted"] = {class_key: "decision_analysis", "scoped_context": {"datasource": "private"}}
    config.agentic_nodes["hidden"] = config.agentic_nodes["pricing"]
    task = SubAgentTaskTool(config, allowed_subagents=["pricing", "other_sql", "restricted"])
    parent = {"tables_by_datasource": {config.current_datasource: "*", "shop": "*"}}
    task.set_parent_node(SimpleNamespace(node_config={"scoped_context": parent}))

    assert task._get_available_types() == ["pricing"]
    assert task._get_available_types(decision_datasource="shop") == ["pricing"]
    description = task.available_tools()[0].description
    assert "- pricing:" in description and "decision_datasource" in description and "shop" in description
    assert "- hidden" not in description and "- restricted" not in description and "- other_sql" not in description
    for target in (None, config.current_datasource):
        result = await task.task(type="pricing", prompt="test", decision_datasource=target)
        assert not result.success and "disallowed" in result.error


@pytest.mark.asyncio
async def test_the_rule_language_comes_from_the_engine_and_the_labels_from_datus(real_agent_config, mock_llm_create):
    """A project copy of either name does not replace what the node was written for."""
    for name in ("dosi-decision", "decision-authoring"):
        override = Path(real_agent_config.project_root) / ".datus/skills" / name
        override.mkdir(parents=True)
        (override / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Copy.\n---\nPROJECT COPY\n")
    package = Path(dosi_engine.skills.directory()) / "dosi-decision"
    reference = package / "references/language.md"
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                content="Ready to draft.",
                tool_calls=[
                    MockToolCall("load_skill", {"skill_name": "decision-authoring"}),
                    MockToolCall("read_file", {"path": str(reference)}),
                ],
            )
        ]
    )
    node = create_interactive_node("decision_analysis", real_agent_config)
    node.input = create_node_input("Decide which items to promote", node)
    try:
        actions = [action async for action in node.execute_stream()]
        assert actions[-1].status == ActionStatus.SUCCESS, actions[-1].output
        prompt = node._get_session_system_prompt()
        body = (package / "SKILL.md").read_text(encoding="utf-8").split("---", 2)[2].strip()
        assert body in prompt.split('<required_skill name="dosi-decision">', 1)[1]
        assert "PROJECT COPY" not in prompt
        labels, language = [call["output"] for call in mock_llm_create.tool_results]
        assert "Pass an object like this as `labels`" in labels["result"]
        assert "PROJECT COPY" not in labels["result"]
        assert language["success"] == 1, language
        assert reference.read_text(encoding="utf-8").splitlines()[0] in str(language["result"])
    finally:
        await node.aclose()
