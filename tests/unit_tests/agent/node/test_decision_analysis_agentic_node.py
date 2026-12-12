"""Project decisions share the same direct and delegated node contract."""

from types import SimpleNamespace

import pytest

from datus.agent.node.node_factory import create_interactive_node
from datus.configuration.scoped_context_overrides import effective_subagent
from datus.tools.func_tool.decision_authoring_tools import DecisionAuthoringTools
from datus.tools.func_tool.sub_agent_task_tool import SubAgentTaskTool


@pytest.mark.asyncio
@pytest.mark.parametrize("delegated", [True, False])
async def test_project_file_host_follows_execution_scope(real_agent_config, delegated):
    config = real_agent_config
    seen = []

    def host(scope):
        seen.append(scope)
        return SimpleNamespace()

    config.decision_file_host = host
    if delegated:
        node = SubAgentTaskTool(config)._create_node("decision_analysis")
    else:
        node = create_interactive_node("decision_analysis", config)
    try:
        tools = node._tool_set.select(node.spec.tools)
        assert {"start_new_decision", "read_decision", "save_decision"} <= {tool.name for tool in tools}
        assert seen[-1].allows_file(seen[-1].root / "decisions/reorder/manifest.json")
        assert not seen[-1].allows_file(seen[-1].root / ".datus/config.yml")
    finally:
        await node.aclose()


def test_save_returns_host_conflict_as_tool_error():
    def save(**inputs):
        assert inputs["base_digest"] == "older"
        raise ValueError("File changed")

    tools = DecisionAuthoringTools(SimpleNamespace(save=save))
    result = tools.save_decision("reorder", "code", "model", "en", {}, "older")
    assert result.success == 0
    assert result.error == "File changed"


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
