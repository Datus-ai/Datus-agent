# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import json
import re
from pathlib import Path
from unittest.mock import Mock

import pytest

from datus.agent.node.explore_agentic_node import ExploreAgenticNode
from datus.agent.node.feedback_agentic_node import FeedbackAgenticNode
from datus.agent.node.node_factory import create_interactive_node
from datus.agent.node.ontology_analyst_agentic_node import OntologyAnalystAgenticNode
from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
from datus.agent.node.sql_summary_agentic_node import SqlSummaryAgenticNode
from datus.agent.node.stream_run_context import StreamRunContext
from datus.configuration.node_type import NodeType
from datus.prompts.prompt_manager import get_prompt_manager
from datus.schemas.action_history import ActionHistoryManager
from datus.schemas.chat_agentic_node_models import ChatNodeInput
from datus.schemas.explore_agentic_node_models import ExploreNodeInput
from datus.schemas.fix_node_models import FixInput
from datus.schemas.node_models import SQLContext, SqlTask
from datus.schemas.semantic_agentic_node_models import SemanticNodeInput
from datus.schemas.sql_summary_agentic_node_models import SqlSummaryNodeInput
from datus.tools.llms_tools.autofix_sql import autofix_sql
from datus.utils.exceptions import DatusException, ErrorCode

TEMPLATE_DIR = Path(__file__).resolve().parents[3] / "datus/prompts/prompt_templates"


@pytest.fixture(params=["gen_sql_summary", "feedback"])
def versioned_node(request, real_agent_config, mock_llm_create):
    if request.param == "gen_sql_summary":
        return SqlSummaryAgenticNode(request.param, agent_config=real_agent_config, execution_mode="workflow")
    return FeedbackAgenticNode(agent_config=real_agent_config, execution_mode="workflow")


def test_system_prompt_version_switch_rebuilds_same_session_snapshot(versioned_node):
    node = versioned_node
    template = f"{node.get_node_name()}_system"
    manager = get_prompt_manager(agent_config=node.agent_config)
    manager.user_templates_dir.mkdir(parents=True, exist_ok=True)
    (manager.user_templates_dir / f"{template}_0.1.j2").write_text("configured_version_sentinel", encoding="utf-8")
    (manager.user_templates_dir / f"{template}_0.2.j2").write_text("requested_version_sentinel", encoding="utf-8")
    node.node_config["prompt_version"] = "0.1"

    configured = node._get_session_system_prompt()
    before = node.session_manager.load_system_prompt_snapshot(node.session_id)
    assert "configured_version_sentinel" in configured
    assert before["prompt_template_sha256"] == manager.template_fingerprint(template, version="0.1")
    assert node._get_session_system_prompt() == configured

    requested = node._get_session_system_prompt(prompt_version="0.2")
    after = node.session_manager.load_system_prompt_snapshot(node.session_id)
    assert "requested_version_sentinel" in requested
    assert after["prompt_version"] == "0.2"
    assert after["prompt_template_sha256"] == manager.template_fingerprint(template, version="0.2")
    assert after["prompt"] == requested
    assert node._get_session_system_prompt(prompt_version="0.2") == requested


def test_system_prompt_reports_missing_explicit_version(versioned_node):
    with pytest.raises(DatusException) as exc:
        versioned_node._get_session_system_prompt(prompt_version="99.99")

    assert exc.value.code == ErrorCode.COMMON_TEMPLATE_NOT_FOUND
    assert exc.value.message_args["version"] == "99.99"


def test_chat_rejects_an_unknown_explicit_prompt_version_on_resume(real_agent_config, mock_llm_create):
    node = create_interactive_node(None, real_agent_config, execution_mode="workflow")
    default_prompt = node._get_session_system_prompt()

    with pytest.raises(DatusException) as exc:
        node._get_session_system_prompt(prompt_version="9.9")

    assert exc.value.code == ErrorCode.COMMON_CONFIG_ERROR
    assert "chat_system_9.9.j2" in exc.value.message_args["config_error"]
    assert node._get_session_system_prompt() == default_prompt


@pytest.mark.parametrize(
    "agent_name,configured,configured_version,requested,template,version",
    [
        (None, None, None, None, "chat_system", "1.3"),
        (None, None, "1.2", None, "chat_system", "1.2"),
        (None, None, "1.2", "1.3", "chat_system", "1.3"),
        (None, "missing", None, "9.9", "chat_system", "1.3"),
        ("analytics_explorer", "missing", None, "1.3", "analytics_explorer_system", "1.0"),
    ],
)
def test_conversational_prompt_version_matches_render_and_snapshot(
    real_agent_config, mock_llm_create, agent_name, configured, configured_version, requested, template, version
):
    real_agent_config.prompt_version = "1.0"
    node = create_interactive_node(agent_name, real_agent_config, execution_mode="workflow")
    node.node_config["system_prompt"] = configured or node.get_node_name()
    node.node_config["prompt_version"] = configured_version

    rendered = node._get_session_system_prompt(prompt_version=requested)
    snapshot = node.session_manager.load_system_prompt_snapshot(node.session_id)
    manager = get_prompt_manager(agent_config=real_agent_config)
    prefix = manager.get_raw_template(template, version=version).split("{", 1)[0].rstrip()

    assert rendered.startswith(prefix)
    assert snapshot["prompt"] == rendered
    assert snapshot["system_prompt_template"] == template
    assert snapshot["prompt_version"] == version
    assert snapshot["prompt_template_sha256"] == manager.template_fingerprint(template, version=version)
    source = node._response_provenance(ChatNodeInput(user_message="Show revenue", prompt_version=requested))
    expected_source = (
        {"_node_class": "chat", "_system_prompt_template": template, "_prompt_version": version}
        if agent_name is None
        else {"_node_class": agent_name}
    )
    assert source == expected_source


def test_chat_explicit_three_component_custom_version_is_preserved(real_agent_config, mock_llm_create):
    from datus.prompts.prompt_manager import get_prompt_manager

    template_dir = get_prompt_manager(agent_config=real_agent_config).user_templates_dir
    template_dir.mkdir(parents=True, exist_ok=True)
    (template_dir / "custom_system_1.0.1.j2").write_text(
        "Custom 1.0.1 prompt.\n\nOutput format: Respond directly in markdown format.\n",
        encoding="utf-8",
    )
    node = create_interactive_node(None, real_agent_config, execution_mode="workflow")
    node.node_config["system_prompt"] = "custom"
    node.node_config["prompt_version"] = "1.0.1"

    rendered = node._get_session_system_prompt()
    snapshot = node.session_manager.load_system_prompt_snapshot(node.session_id)

    assert rendered.startswith("Custom 1.0.1 prompt.")
    assert snapshot["system_prompt_template"] == "custom_system"
    assert snapshot["prompt_version"] == "1.0.1"


def test_sql_summary_template_renders_classification_context(real_agent_config, mock_llm_create):
    node = SqlSummaryAgenticNode("gen_sql_summary", agent_config=real_agent_config, execution_mode="workflow")
    prompt = node._get_system_prompt(
        prompt_version="1.1",
        template_context={
            "existing_subject_trees": ["taxonomy_sentinel/inventory"],
            "similar_items": [{"name": "similar_sql_sentinel", "subject_tree": "inventory/detail"}],
        },
    )

    assert "taxonomy_sentinel/inventory" in prompt
    assert "similar_sql_sentinel" in prompt


def test_sql_summary_resumed_turn_uses_current_similarity_results(real_agent_config, mock_llm_create, monkeypatch):
    node = SqlSummaryAgenticNode("gen_sql_summary", agent_config=real_agent_config, execution_mode="workflow")
    monkeypatch.setattr(
        node.reference_sql_rag,
        "search_reference_sql",
        lambda query_text, top_n: [{"name": f"reference_for_{query_text.split()[-1]}"}],
    )
    node.input = SqlSummaryNodeInput(user_message="Summarize this SQL", sql_query="SELECT * FROM first_table")
    before = node._get_session_system_prompt(template_context=node._prepare_template_context(node.input))
    first_message = node._build_enhanced_message(node.input)
    assert "reference_for_first_table" in first_message

    node.input = node.input.model_copy(update={"sql_query": "SELECT * FROM second_table"})
    after = node._get_session_system_prompt(template_context=node._prepare_template_context(node.input))
    second_message = node._build_enhanced_message(node.input)

    assert after == before
    assert "reference_for_first_table" not in after
    assert "reference_for_second_table" in second_message
    assert "reference_for_first_table" not in second_message


def test_semantic_modeling_scope_change_rebuilds_same_session_snapshot(real_agent_config, mock_llm_create):
    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    node.input = SemanticNodeInput(user_message="Update the order dataset")
    before = node._get_session_system_prompt(template_context=node._prepare_template_context(node.input))
    assert "This run is datasets-only" not in before

    node.authoring_scope = "datasets"
    after = node._get_session_system_prompt(template_context=node._prepare_template_context(node.input))

    assert "Do not author metrics in this datasets-only run" in after
    assert node.session_manager.load_system_prompt_snapshot(node.session_id)["prompt"] == after


def test_ontology_catalog_change_rebuilds_same_session_snapshot(real_agent_config, mock_llm_create, monkeypatch):
    monkeypatch.setattr(OntologyAnalystAgenticNode, "_prepare_ontology", lambda self: None)
    node = OntologyAnalystAgenticNode(
        node_id="ontology_test",
        description="Ontology analyst",
        node_type=NodeType.TYPE_ONTOLOGY_ANALYST,
        agent_config=real_agent_config,
        node_name="ontology_analyst",
    )
    node._set_concept_catalog({"concepts": [{"name": "AirportSentinel"}]})
    before = node._get_session_system_prompt()
    assert '"AirportSentinel"' in before

    node._set_concept_catalog({"concepts": [{"name": "FlightSentinel"}]})
    after = node._get_session_system_prompt()

    assert '"FlightSentinel"' in after
    assert '"AirportSentinel"' not in after
    assert node.session_manager.load_system_prompt_snapshot(node.session_id)["prompt"] == after


@pytest.mark.asyncio
async def test_explore_table_scope_change_rebuilds_same_session_snapshot(real_agent_config, mock_llm_create):
    node = ExploreAgenticNode(
        node_id="explore_test",
        description="Explore scoped tables",
        node_type=NodeType.TYPE_EXPLORE,
        input_data=ExploreNodeInput(user_message="Profile one table", scoped_tables=["first_scope_sentinel"]),
        agent_config=real_agent_config,
        execution_mode="workflow",
    )
    before = node._get_session_system_prompt()
    assert "first_scope_sentinel" in before
    tool_names = node._visible_tool_names()

    node.input = node.input.model_copy(update={"scoped_tables": ["second_scope_sentinel"]})
    await node._before_stream(StreamRunContext(node.input, ActionHistoryManager()))
    after = node._get_session_system_prompt()

    assert node._visible_tool_names() == tool_names
    assert "second_scope_sentinel" in after
    assert "first_scope_sentinel" not in after
    assert node.session_manager.load_system_prompt_snapshot(node.session_id)["prompt"] == after


def _concrete_json_examples():
    pattern = re.compile(r"^[ \t]*```json[ \t]*\n(.*?)^[ \t]*```", re.MULTILINE | re.DOTALL)
    for path in sorted(TEMPLATE_DIR.glob("*.j2")):
        for number, match in enumerate(pattern.finditer(path.read_text(encoding="utf-8")), start=1):
            example = match[1].strip()
            # Rendered payloads and illustrative shapes are not concrete examples.
            if re.fullmatch(r"{{\s*\w+\s*}}", example) or re.search(r":\s*<int>|[,\{]\s*\.\.\.", example):
                continue
            yield pytest.param(example, id=f"{path.name}-{number}")


@pytest.mark.parametrize("example", list(_concrete_json_examples()))
def test_prompt_json_example_parses(example):
    assert isinstance(json.loads(example), (dict, list))


def test_autofix_model_json_decode_error_preserves_original_sql():
    sql = "SELECT missing_field FROM orders"
    model = Mock()
    error = json.JSONDecodeError("Invalid model response", "invalid", 0)
    model.generate_with_json_output.side_effect = error
    input_data = FixInput(sql_task=SqlTask(task="Read orders"), sql_context=SQLContext(sql_query=sql))

    result = autofix_sql(model, input_data, [])

    assert result.success is False
    assert result.error == str(error)
    assert isinstance(result.sql_query, str)
    assert result.sql_query == sql
