"""The registry takes the Dosi engine's tools from the installed engine.

``dosi_tools.json`` is what the pinned engine offers. An upgrade that changes the
list fails here first: read the difference, then write the new list with

    python -m tests.unit_tests.tools.registry.test_dosi_catalog
"""

import json
from pathlib import Path

import pytest

from datus.tools.permission.permission_config import PermissionLevel
from datus.tools.permission.permission_manager import PermissionManager
from datus.tools.permission.profiles import get_profile
from datus.tools.registry import dosi_catalog
from datus.tools.registry.capabilities import TOOL_CAPABILITIES

SAVED = Path(__file__).with_name("dosi_tools.json")


def offered() -> dict:
    return {
        name: {
            "group": tool.group,
            "reads": tool.reads,
            "read_only": tool.read_only,
            "metric_scope": tool.metric_scope,
            "parameters": sorted(tool.input_schema.get("properties", {})),
        }
        for name, tool in sorted(dosi_catalog.dosi_tools().items())
    }


def engine_tool(name="new_tool", *, read_only=True, **meta):
    return {
        "name": name,
        "description": "A tool.",
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": read_only},
        "_meta": {"group": "query", "when": "always", "reads": "warehouse", "user_policy": True, **meta},
    }


def test_the_engine_offers_the_tools_that_were_reviewed():
    from dosi_engine import Workspace

    rows = Workspace("semantic_models").tools(all=True)
    assert len(rows) == 22
    assert len({row["_meta"]["group"] for row in rows}) == 8
    assert dosi_catalog.dosi_tools() == {row["name"]: dosi_catalog.DosiTool.from_engine(row) for row in rows}
    assert offered() == json.loads(SAVED.read_text())


def test_every_engine_tool_has_a_contract():
    for tool in dosi_catalog.dosi_tools().values():
        assert TOOL_CAPABILITIES[tool.tool_id] == tool.definition.capability
        assert tool.capability.access == ("read" if tool.read_only else "write")


def test_a_direct_caller_reads_metrics_and_no_other_data():
    direct = {name for name, tool in dosi_catalog.dosi_tools().items() if tool.capability.direct_call}
    assert {"query_metrics", "get_dataset", "attribute_dimensions"} <= direct
    assert not direct & {"select_records", "compile_select", "validate", "run_decision"}


@pytest.mark.parametrize("profile", ["normal", "auto"])
def test_a_profile_allows_what_reads_and_asks_before_what_writes(profile):
    manager = PermissionManager(global_config=get_profile(profile))
    levels = {name: manager.check_permission("semantic_tools", name, "chat") for name in dosi_catalog.dosi_tools()}
    writers = {name for name, tool in dosi_catalog.dosi_tools().items() if not tool.read_only}
    assert writers, "the list has a tool that writes"
    assert {name for name, level in levels.items() if level == PermissionLevel.ASK} == writers
    assert {level for name, level in levels.items() if name not in writers} == {PermissionLevel.ALLOW}


def test_groups_name_no_tool_that_writes_and_no_decision_runs():
    names = dosi_catalog.dosi_tool_names()
    assert "query_metrics" in names
    assert not {name for name in names if dosi_catalog.dosi_tools()[name].group == "decision"}
    assert not {name for name in names if not dosi_catalog.dosi_tools()[name].read_only}


@pytest.mark.parametrize(
    ("meta", "exceeds"),
    [
        ({"reads": "model"}, False),
        ({"reads": "warehouse", "metric_scope": True}, False),
        ({"reads": "warehouse", "metric_scope": False}, True),
        ({"reads": "warehouse"}, True),
        ({"reads": "compile"}, True),
        ({"reads": "history"}, False),
    ],
)
def test_only_a_mark_of_the_engine_puts_a_data_tool_within_a_grant_of_metrics(meta, exceeds):
    assert dosi_catalog.DosiTool.from_engine(engine_tool(**meta)).exceeds_metrics is exceeds


if __name__ == "__main__":
    SAVED.write_text(json.dumps(offered(), indent=2) + "\n")
