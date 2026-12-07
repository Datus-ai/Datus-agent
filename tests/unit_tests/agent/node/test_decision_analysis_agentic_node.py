# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Exercise decision dispatch and read-only access to the task snapshot."""

from hashlib import sha256
from pathlib import Path

import pytest

from datus.agent.node.node import Node
from datus.configuration.node_type import NodeType
from datus.schemas.configurable_agentic_node_models import ConfigurableNodeInput
from datus.tools.func_tool.decision_metric_tools import DecisionMetricTools


@pytest.mark.asyncio
@pytest.mark.parametrize("with_snapshot", [False, True])
async def test_decision_file_tools_follow_manifest(real_agent_config, with_snapshot):
    config = real_agent_config
    root = Path(config.project_root)
    directory = root / "subject/semantic_models/retail"
    directory.mkdir(parents=True)
    selected, unrelated = directory / "orders[1].yml", directory / "orders1.yml"
    selected.write_text("marker: selected")
    unrelated.write_text("marker: unrelated")
    config.agentic_nodes = {"decision_analysis": {"node_class": "decision_analysis"}}
    relative = selected.relative_to(root).as_posix()
    if with_snapshot:
        config.agentic_nodes["decision_analysis"]["decision_context"] = {
            "semantic_asset": {
                "metrics": [{"uid": "selected", "name": "revenue", "nodeUid": "retail", "path": "Finance/revenue"}],
                "models": [{"uid": "retail", "datasourceId": config.current_datasource, "path": relative}],
            }
        }
    node = Node.new_instance("decision", "Task", NodeType.TYPE_DECISION_ANALYSIS, agent_config=config)
    try:
        fs = node._make_filesystem_tool()
        expected = [relative] if with_snapshot else []
        assert fs.read_file(relative).success == int(with_snapshot)
        assert fs.read_file(str(unrelated)).success == 0
        assert fs.glob("**/*.yml").result["files"] == expected
        assert [row["file"] for row in fs.grep("marker").result["matches"]] == expected
        assert fs.write_file("analysis/notes.md", "draft").success == 1
        assert fs.read_file("analysis/notes.md").result == "draft"
        assert fs.write_file(relative, "changed").success == 0
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_metric_connection_coordinates_follow_only_the_active_source(real_agent_config):
    config = real_agent_config
    source = config.current_datasource
    config.services.datasources["other"] = config.services.datasources[source]
    root = Path(config.project_root)
    snapshot = root / "subject/semantic_models/retail/orders.yml"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"version: 0.2.0.dev0")
    models, metrics = [], []
    for name in (source, "other"):
        models.append(
            dict(
                uid=name,
                datasourceId=name,
                path=snapshot.relative_to(root).as_posix(),
                contentHash=sha256(snapshot.read_bytes()).hexdigest(),
            )
        )
        metrics.append(dict(uid=name, name="orders", nodeUid=name, path="Finance/orders"))
    config.agentic_nodes = {
        "decision_analysis": {"decision_context": {"semantic_asset": {"models": models, "metrics": metrics}}}
    }
    node = Node.new_instance("decision", "Task", NodeType.TYPE_DECISION_ANALYSIS, agent_config=config)
    try:
        node.execution_scope.prepare(
            None,
            ConfigurableNodeInput(
                user_message="Inspect", catalog="review_catalog", database="review_db", db_schema="review_schema"
            ),
        )
        tools = DecisionMetricTools(node.execution_scope, node.decision_context["semantic_asset"])
        active, _ = tools._selected_model([source])
        other, _ = tools._selected_model(["other"])
        profile = active.runtime_connection_config().db_config
        assert [profile[key] for key in ("catalog", "database", "schema")] == [
            "review_catalog",
            "review_db",
            "review_schema",
        ]
        assert "review_schema" not in other.runtime_connection_config().db_config.values()
    finally:
        await node.aclose()
