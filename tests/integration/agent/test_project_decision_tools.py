"""Exercise the project tool host through the same SDK tools exposed to chat."""

import copy
import json
import sqlite3

import dosi_engine
import duckdb
import pytest

from datus.agent.node.node_factory import create_interactive_node
from datus.configuration.agent_config import AgentConfig
from datus.tools.decision_files import DecisionFiles
from datus.tools.func_tool.sub_agent_task_tool import SubAgentTaskTool


@pytest.mark.component
@pytest.mark.asyncio
@pytest.mark.parametrize("delegated", [False, True], ids=["selected", "delegated"])
async def test_chat_tools_round_trip_project_decision(agent_config, delegated, tmp_path):
    config = copy.deepcopy(agent_config)
    config._request_language = "ja"
    config._project_root = tmp_path
    db = tmp_path / "stock.db"
    with sqlite3.connect(db) as connection:
        connection.executescript("CREATE TABLE items(id INTEGER PRIMARY KEY); INSERT INTO items VALUES (1);")
    config.services = AgentConfig(
        nodes={}, services={"datasources": {"stock": {"type": "sqlite", "uri": str(db), "default": True}}}
    ).services
    config.current_datasource = "stock"
    config.decision_file_host = DecisionFiles.for_local
    model = tmp_path / "subject/semantic_models/stock/items.yml"
    model.parent.mkdir(parents=True)
    model.write_text("""version: "0.3.0.dev0"
name: stock
datasets:
  - name: items
    source: items
    primary_key: [id]
    fields:
      - {name: id, expression: {sql: id}}
""")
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
            labels={"names": {"OK": "在庫あり"}, "parameters": {}, "rules": {}},
            base_digest=draft["fileDigest"],
        )
        assert saved["defaultLocale"] == "ja"
        assert saved["labelsByLocale"] == {"ja": {"names": {"OK": "在庫あり"}, "parameters": {}, "rules": {}}}
        by_name = await invoke("read_decision", decision_name="Stock")
        read = await invoke("read_decision", decision_slug="stock")
        assert by_name == read
        assert read["fileDigest"] == saved["fileDigest"]
        assert read["code"] == saved["code"]
        folder = tmp_path / "decisions/stock"
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["datasource_ids"] == ["stock"]
        assert manifest["models"] == [{"datasource_id": "stock", "path": "subject/semantic_models/stock/items.yml"}]
        assert json.loads((folder / "labels.json").read_text(encoding="utf-8"))["defaultLocale"] == "ja"

        trial = await invoke(
            "preview_decision",
            decision_slug="stock",
            file_digest=saved["fileDigest"],
            as_of="2026-07-16",
            keys={"id": 1},
        )
        assert trial["subjects"][0]["key"] == {"id": 1}
        assert trial["subjects"][0]["outcome"] == "OK"
        definition = folder / "definition.decision"
        assert definition.read_text() == saved["code"]
        engine = dosi_engine.Engine(model_path=str(model))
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
  - name: sales
    source: sales
    fields:
      - {name: item_id, expression: {sql: item_id}}
      - {name: qty, expression: {sql: qty}}
      - {name: day, datatype: Date, dimension: {is_time: true}, expression: {sql: day}}
relationships:
  - name: sold_item
    from: sales
    to: items
    from_columns: [item_id]
    to_columns: [id]
metrics:
  - name: units_sold
    expression: {sql: SUM(sales.qty)}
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

    db = tmp_path / "growth.duckdb"
    with duckdb.connect(str(db)) as connection:
        connection.execute("CREATE TABLE items(id INTEGER PRIMARY KEY)")
        connection.execute("INSERT INTO items VALUES (1), (2)")
        connection.execute("CREATE TABLE sales(item_id INTEGER, qty INTEGER, day DATE)")
        connection.execute(
            "INSERT INTO sales VALUES (1, 10, '2026-07-08'), (1, 14, '2026-07-14'), (2, 4, '2026-07-14')"
        )

    request = {"decisions": str(definition), "name": "growth_check", "as_of": "2026-07-16", "keys": {"id": [1, 2]}}
    for params, expected, threshold in [({}, "PROMOTE", 0.3), ({"growth": 0.5}, "KEEP", 0.5)]:
        result = engine.decide({**request, "params": params}, dialect="duckdb", db_path=str(db))
        rows = {row["key"]["id"]: row for row in result["subjects"]}
        assert rows[1]["outcome"] == expected
        assert rows[1]["args"] == {"recent": 14, "baseline": 10, "growth": threshold}
        assert rows[2]["outcome"] == "REVIEW"
        assert rows[2]["args"] == {"baseline": 0}
