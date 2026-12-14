# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Dashboard subagent naming offered to the main chat agent by the bundled bootstrap skills."""

import json

import pytest

from datus.agent.node.chat_agentic_node import ChatAgenticNode
from datus.cli.bootstrap_bi_subagents import build_sub_agent_name

TOOL = "resolve_dashboard_subagent_base_name"


def _chat_tools(agent_config) -> dict:
    node = ChatAgenticNode(node_id="chat", description="chat", node_type="chat", agent_config=agent_config)
    return {tool.name: tool for tool in node.tools}


@pytest.mark.component
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "platform,title",
    [("superset", "Revenue Bootstrap c1a45a2981"), ("grafana", "Q3 · Churn-Rate (EU)"), ("superset", "销售看板 2024")],
)
async def test_chat_agent_names_dashboard_subagents_like_the_picker(agent_config, monkeypatch, platform, title):
    """The /bootstrap-bi shortcut (chat) must name a dashboard pair exactly like the interactive picker."""
    monkeypatch.setattr(agent_config, "config_mutable", True)
    tools = _chat_tools(agent_config)
    assert TOOL in tools, sorted(tools)

    result = await tools[TOOL].on_invoke_tool(None, json.dumps({"platform": platform, "dashboard_title": title}))

    expected = build_sub_agent_name(platform, title)
    assert result["success"] == 1, result
    assert result["result"] == {"base_name": expected, "attribution_name": f"{expected}_attribution"}


@pytest.mark.component
def test_read_only_chat_agent_is_not_offered_dashboard_subagent_naming(agent_config, monkeypatch):
    """Without a mutable config there is no create-subagent step, so the naming tool is not offered."""
    monkeypatch.setattr(agent_config, "config_mutable", False)
    tools = _chat_tools(agent_config)
    assert "load_skill" in tools
    assert TOOL not in tools
