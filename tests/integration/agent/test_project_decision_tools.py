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
    config._request_language = "ja"
    stored = {}

    def create(*, slug, name, description):
        stored.update(slug=slug, name=name, description=description, fileDigest="draft")
        return stored.copy()

    def save(*, slug, code, model_path, default_locale, labels_by_locale, base_digest, **_):
        assert slug == stored["slug"] and base_digest == stored["fileDigest"]
        stored.update(
            code=code,
            modelPath=model_path,
            defaultLocale=default_locale,
            labelsByLocale=labels_by_locale,
            fileDigest="saved",
        )
        return stored.copy()

    def read_files(*, slug):
        assert slug == stored["slug"]
        return stored.copy()

    def preview_saved(*, slug, file_digest, as_of, keys, params):
        assert slug == stored["slug"] and file_digest == stored["fileDigest"]
        assert as_of == "2026-07-16" and params == {}
        return {"subjects": [{"key": keys, "outcome": "OK"}]}

    config.decision_file_host = lambda scope: SimpleNamespace(
        create=create, read_files=read_files, save=save, preview_saved=preview_saved
    )
    node = (
        SubAgentTaskTool(config)._create_node("decision_analysis")
        if delegated
        else create_interactive_node("decision_analysis", config)
    )
    try:
        exposed = {tool.name: tool for tool in node._tool_set.select(node.spec.tools)}
        assert "locale 'ja'" in exposed["save_decision"].description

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
            labels={"OK": "在庫あり"},
            base_digest=draft["fileDigest"],
        )
        assert saved["defaultLocale"] == "ja"
        assert saved["labelsByLocale"] == {"ja": {"OK": "在庫あり"}}
        assert await invoke("read_decision", decision_slug="stock") == saved

        trial = await invoke(
            "preview_decision",
            decision_slug="stock",
            file_digest=saved["fileDigest"],
            as_of="2026-07-16",
            keys={"id": 1},
        )
        assert trial["subjects"] == [{"key": {"id": 1}, "outcome": "OK"}]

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


@pytest.mark.component
def test_bundled_growth_example_plans_both_windows(tmp_path):
    from datus.utils.resource_utils import package_data_path

    guide = package_data_path("resources/skills/dosi-decision/references/decision-language.md")
    definitions = guide.read_text(encoding="utf-8").split("```decision\n")
    code = next(block.split("```")[0] for block in definitions if block.startswith("decision growth_check "))
    definition = tmp_path / "growth.decision"
    definition.write_text(code, encoding="utf-8")
    engine = dosi_engine.Engine(
        model_text="""version: "0.3.0.dev0"
name: inventory
datasets:
  - name: items
    source: items
    primary_key: [id]
    fields:
      - {name: id, expression: {sql: id}}
      - {name: qty, expression: {sql: qty}}
      - {name: day, datatype: Date, dimension: {is_time: true}, expression: {sql: day}}
metrics:
  - name: units_sold
    expression: {sql: SUM(items.qty)}
"""
    )
    view = engine.describe_decision(str(definition), "growth_check", as_of="2026-07-16")
    reads = view["reads"]["metrics"]
    windows = [read["query"]["time_range"] for read in reads]
    assert sorted((window["start"], window["end"]) for window in windows) == [
        ("2026-07-03", "2026-07-10"),
        ("2026-07-10", "2026-07-17"),
    ]
    for read in reads:
        assert engine.compile(read["query"], dialect="starrocks")["sql"]
