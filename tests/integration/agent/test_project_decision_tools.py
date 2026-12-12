"""Exercise the project tool host through the same SDK tools exposed to chat."""

import copy
import json
from types import SimpleNamespace

import dosi_engine
import pytest

from datus.agent.node.node_factory import create_interactive_node
from datus.tools.func_tool.sub_agent_task_tool import SubAgentTaskTool


@pytest.mark.component
@pytest.mark.asyncio
@pytest.mark.parametrize("delegated", [False, True], ids=["selected", "delegated"])
async def test_chat_tools_round_trip_project_decision(agent_config, delegated, tmp_path):
    config = copy.deepcopy(agent_config)
    stored = {}

    def create(*, slug, name, description):
        stored.update(slug=slug, name=name, description=description, fileDigest="draft")
        return stored.copy()

    def save(*, slug, code, model_path, locale, labels, base_digest, **_):
        assert slug == stored["slug"] and base_digest == stored["fileDigest"]
        stored.update(code=code, modelPath=model_path, locale=locale, labels=labels, fileDigest="saved")
        return stored.copy()

    def read_files(*, slug):
        assert slug == stored["slug"]
        return stored.copy()

    config.decision_file_host = lambda scope: SimpleNamespace(create=create, read_files=read_files, save=save)
    node = (
        SubAgentTaskTool(config)._create_node("decision_analysis")
        if delegated
        else create_interactive_node("decision_analysis", config)
    )
    try:
        exposed = {tool.name: tool for tool in node._tool_set.select(node.spec.tools)}

        async def invoke(tool_name, **args):
            response = await exposed[tool_name].on_invoke_tool(None, json.dumps(args))
            assert response["success"], response["error"]
            return response["result"]

        draft = await invoke("start_new_decision", slug="stock", name="Stock", description="Stock check")
        saved = await invoke(
            "save_decision",
            decision_slug=draft["slug"],
            code="decision stock for items\n  OK",
            model_path="subject/semantic_models/stock/items.yml",
            locale="en",
            labels={"OK": "Available"},
            base_digest=draft["fileDigest"],
        )
        assert saved["labels"] == {"OK": "Available"}
        assert await invoke("read_decision", decision_slug="stock") == saved

        # Parse the exact definition sent through the SDK, including its unconditional outcome.
        definition = tmp_path / "definition.decision"
        definition.write_text(saved["code"], encoding="utf-8")
        engine = dosi_engine.Engine(
            model_text="""version: "0.3.0.dev0"
name: stock
datasets:
  - name: items
    source: items
    primary_key: [id]
    fields:
      - {name: id, expression: {sql: id}}
"""
        )
        view = engine.describe_decision(str(definition), saved["slug"])
        assert view["subject"] == "items"
        assert view["tree"]["outcome"]["name"] == "OK"
    finally:
        await node.aclose()
