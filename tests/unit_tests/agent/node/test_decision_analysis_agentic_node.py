"""Project decisions share the same direct and delegated node contract."""

from types import SimpleNamespace

import pytest

from datus.agent.node.node_factory import create_interactive_node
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
