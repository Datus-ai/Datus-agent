# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Small real-model acceptance cases using the existing nightly Agent fixture."""

import json
import os

import pytest

from datus.agent.node.node_factory import create_interactive_node, create_node_input, supports_interactive_plan_mode
from datus.schemas.action_history import ActionRole, ActionStatus

SEMANTIC_PROPOSAL_CAPABILITIES = (
    "Draft and revise semantic model and metric definition proposals from supplied schemas and definitions. "
    "Return proposed definitions without live discovery, file changes or publication. "
    "Does not answer ordinary questions about existing data."
)


@pytest.mark.nightly
@pytest.mark.product_e2e
@pytest.mark.asyncio
@pytest.mark.timeout(120)
@pytest.mark.skipif(not os.getenv("DEEPSEEK_API_KEY"), reason="DEEPSEEK_API_KEY is not configured")
@pytest.mark.parametrize("query_database", [False, True], ids=["instructions-json", "sqlite-tool-json"])
async def test_configurable_subagent_real_model(nightly_agent_config, query_database):
    from pathlib import Path

    from datus.utils.exceptions import ToolScopeDenied

    config = nightly_agent_config
    declaration = {
        "node_class": "configurable",
        "instructions": "Follow the user's requested JSON contract exactly. Use only supplied capabilities.",
        "output": {"format": "json"},
    }
    if query_database:
        declaration.update(tools=["db_tools.execute_sql"], scoped_context={"datasource": config.current_datasource})
        prompt = 'Use execute_sql to count all rows in the schools table. Return only {"count": <integer>}.'
    else:
        prompt = 'For the topic ontology, return exactly {"topic": "ontology", "ready": true}.'
    config.agentic_nodes["nightly_configurable"] = declaration
    assert supports_interactive_plan_mode("nightly_configurable", config) is False

    node = create_interactive_node("nightly_configurable", config, execution_mode="workflow")
    node.max_turns = 3
    node.input = create_node_input(prompt, node)
    try:
        scope = node.execution_scope
        sessions = Path(node.session_manager.session_dir)
        archive = sessions / node.session_id / "data"
        scope.require_tool_scope("filesystem_tools.glob", {"path": str(archive), "pattern": "**/*.json"})
        with pytest.raises(ToolScopeDenied):
            scope.require_tool_scope("filesystem_tools.write_file", {"path": str(archive / "result.json")})
        with pytest.raises(ToolScopeDenied):
            scope.require_tool_scope("filesystem_tools.glob", {"path": str(sessions / "other" / "data")})

        actions = [action async for action in node.execute_stream()]
        assert node.result.success is True, node.result.error
        calls = [action for action in actions if action.role == ActionRole.TOOL]
        if query_database:
            assert any(
                action.function_name() == "execute_sql" and action.status == ActionStatus.SUCCESS for action in calls
            )
            assert node.result.data == {"count": 17686}
        else:
            assert calls == []
            assert node.result.data == {"topic": "ontology", "ready": True}
    finally:
        await node.aclose()


def _routing_chat(config, description=SEMANTIC_PROPOSAL_CAPABILITIES, *, ontology=False):
    # This configurable replacement only drafts supplied definitions. Advertising
    # the builtin author's mandatory discovery/reconciliation would conflict with
    # both its actual implementation and the live test's no-discovery request.
    definition = (
        '{"concept": "<concept name>", "identifier": "<key column>", "name_column": "<display name column>"}'
        if ontology
        else '"<complete dataset and requested metric expressions>"'
    )
    config.agentic_nodes["semantic_modeling"] = {
        "node_class": "configurable",
        "description": description,
        "instructions": (
            "You are a routing acceptance delegate. This acceptance run only drafts a proposal, "
            "with no file or data writes. Supply the complete proposed definition in one response. "
            "Use only the caller-supplied schema and definitions; do not add fields or infer other tables. "
            "For both the initial proposal and every follow-up revision, return only a JSON object in this form: "
            '{"status":"proposed","proposal_id":"modeling-proposal","definition":' + definition + "}. "
            "Do not claim inspection, validation or publication."
        ),
        "scoped_context": {"datasource": config.current_datasource, "tables": "schools"},
        "output": {"format": "json"},
        "max_turns": 2,
    }
    config.agentic_nodes.setdefault("chat", {}).update(
        tools="db_tools.execute_sql,sub_agent_tools.task", subagents="semantic_modeling", max_turns=4
    )
    return create_interactive_node(None, config, execution_mode="workflow")


async def _run_chat(node, message):
    node.input = create_node_input(message, node)
    actions = [action async for action in node.execute_stream()]
    assert node.result.success is True, node.result.error
    return actions


def _task_calls(actions):
    return [
        action
        for action in actions
        if action.role == ActionRole.TOOL and action.action_type == "task" and action.status == ActionStatus.SUCCESS
    ]


def _arguments(call):
    arguments = call.input["arguments"]
    return json.loads(arguments) if isinstance(arguments, str) else arguments


@pytest.mark.nightly
@pytest.mark.product_e2e
@pytest.mark.asyncio
@pytest.mark.timeout(120)
@pytest.mark.skipif(not os.getenv("DEEPSEEK_API_KEY"), reason="DEEPSEEK_API_KEY is not configured")
async def test_chat_answers_data_question_without_modeling_handoff(nightly_agent_config):
    node = _routing_chat(nightly_agent_config)
    try:
        actions = await _run_chat(
            node, "How many rows are in the schools table? Answer from the database without changing definitions."
        )
        assert not any(action.role == ActionRole.TOOL and action.action_type == "task" for action in actions)
        assert any(action.action_type == "execute_sql" and action.status == ActionStatus.SUCCESS for action in actions)
        assert "17686" in node.result.response.replace(",", "")
    finally:
        await node.aclose()


@pytest.mark.nightly
@pytest.mark.product_e2e
@pytest.mark.asyncio
@pytest.mark.timeout(120)
@pytest.mark.skipif(not os.getenv("DEEPSEEK_API_KEY"), reason="DEEPSEEK_API_KEY is not configured")
async def test_chat_delegates_semantic_proposal_using_capabilities(nightly_agent_config):
    """Exercise real routing, with a definition proposal rather than asset publication."""
    node = _routing_chat(nightly_agent_config)
    try:
        actions = await _run_chat(
            node,
            "Use this supplied schema as the complete input: schools(CDSCode TEXT PRIMARY KEY, School TEXT). "
            "Draft one combined semantic model proposal that includes the school_count metric defined as COUNT(*). "
            "No live discovery is requested. Return the proposal without writing or publishing assets.",
        )
        calls = _task_calls(actions)
        assert len(calls) == 1, {
            "tool_actions": [
                {"name": action.action_type, "status": action.status, "output": action.output}
                for action in actions
                if action.role == ActionRole.TOOL
            ],
            "response": node.result.response,
            "task_description": node.sub_agent_task_tool.available_tools()[0].description,
        }
        assert _arguments(calls[0])["type"] == "semantic_modeling"
    finally:
        await node.aclose()


@pytest.mark.nightly
@pytest.mark.product_e2e
@pytest.mark.asyncio
@pytest.mark.timeout(120)
@pytest.mark.skipif(not os.getenv("DEEPSEEK_API_KEY"), reason="DEEPSEEK_API_KEY is not configured")
async def test_chat_delegates_ontology_proposal_and_resumes_its_owner(nightly_agent_config):
    """The same public name advertises enhanced capabilities; no private runtime is exercised."""
    node = _routing_chat(
        nightly_agent_config,
        "Create and revise semantic models, metrics, ontology concepts and mappings. "
        "Own coordinated modeling proposals and their follow-up changes. "
        "Do not answer ordinary existing-data questions.",
        ontology=True,
    )
    try:
        actions = await _run_chat(
            node,
            "Use this supplied schema as the complete input: schools(CDSCode TEXT PRIMARY KEY, School TEXT). "
            "Draft a School ontology concept identified by CDSCode and map its name to School, "
            "keeping the semantic model and mapping consistent. No live discovery is requested. "
            "Request a single draft. Return the owner's first successful proposal as delivered, "
            "including its short JSON summary. Wait for my feedback before asking for revisions. "
            "Do not write or publish assets.",
        )
        calls = _task_calls(actions)
        assert len(calls) == 1, [(a.status, a.output) for a in actions if a.action_type == "task"]
        assert _arguments(calls[0])["type"] == "semantic_modeling"
        output = calls[0].output.get("raw_output", calls[0].output)
        result = output["result"]
        session_id = result["session_id"]
        expected = {
            "status": "proposed",
            "proposal_id": "modeling-proposal",
            "definition": {"concept": "School", "identifier": "CDSCode", "name_column": "School"},
        }
        assert json.loads(result["response"]) == expected
        actions = await _run_chat(
            node,
            "Request one revision of that same proposal: name the School concept Academy and keep the other decisions. "
            "Return the owner's revised JSON summary as delivered.",
        )
        calls = _task_calls(actions)
        assert len(calls) == 1, [(a.status, a.output) for a in actions if a.action_type == "task"]
        assert _arguments(calls[0])["type"] == "semantic_modeling"
        assert _arguments(calls[0])["session_id"] == session_id
        revision = calls[0].output.get("raw_output", calls[0].output)["result"]
        assert json.loads(revision["response"]) == {
            **expected,
            "definition": {**expected["definition"], "concept": "Academy"},
        }
    finally:
        await node.aclose()
