# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Exercise decision dispatch and read-only access to the task snapshot."""

from pathlib import Path

import pytest

from datus.agent.node.decision_analysis_agentic_node import DecisionAnalysisAgenticNode
from datus.agent.node.node import Node
from datus.configuration.node_type import NodeType
from tests.unit_tests.mock_llm_model import MockLLMResponse, MockToolCall


@pytest.mark.asyncio
async def test_decision_task_reads_only_its_snapshot(real_agent_config, mock_llm_create):
    config = real_agent_config
    root = Path(config.project_root)
    config.agentic_nodes = {"decision_analysis": {"node_class": "decision_analysis"}}
    config.session_dir = str(root.parent / "sessions")
    config.session_dir_scoped = True
    paths = []
    for source in ("sales", "operations"):
        path = root / "subject" / "semantic_models" / source / "daily.yml"
        path.parent.mkdir(parents=True)
        path.write_text(f"version: 0.1.1\nsemantic_model:\n  - name: {source}_daily\n")
        paths.append(path.relative_to(root).as_posix())

    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                content="Reviewed metrics",
                tool_calls=[MockToolCall("read_file", {"path": path}) for path in paths],
            )
        ]
    )
    node = Node.new_instance("workflow_step", "Decision task", NodeType.TYPE_DECISION_ANALYSIS, agent_config=config)
    assert isinstance(node, DecisionAnalysisAgenticNode)
    assert node.get_node_name() == "decision_analysis"
    try:
        assert not node.execution_scope.allows_file(root.parent / "sessions" / "private.yml")
        assert not node.execution_scope.allows_file(root / "notes.txt")
        node.input = NodeType.type_input(NodeType.TYPE_DECISION_ANALYSIS, {"user_message": "Read the selected metrics"})
        async for _ in node.execute_stream():
            pass
        assert node.result.success is True, node.result.error
        for source, result in zip(("sales", "operations"), mock_llm_create.tool_results, strict=True):
            assert f"{source}_daily" in str(result["output"])
            assert (
                (root / "subject" / "semantic_models" / source / "daily.yml").read_text().startswith("version: 0.1.1")
            )
        restored = Node.from_dict(node.to_dict(), config)
        try:
            assert isinstance(restored, DecisionAnalysisAgenticNode)
            assert restored.input.user_message == node.input.user_message
            assert restored.result.response == node.result.response
        finally:
            await restored.aclose()
    finally:
        await node.aclose()
