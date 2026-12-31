# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Exercise the actual common loop, factories, scoped tools and runtime lifecycle."""

import asyncio
import json
import logging
from pathlib import Path

import pytest

from datus.agent.node.node import Node
from datus.agent.node.node_factory import create_interactive_node, create_node_input
from datus.schemas.action_history import ActionStatus
from datus.schemas.configurable_agentic_node_models import ConfigurableNodeInput
from datus.tools.proxy.tool_result_channel import ToolResultChannel
from tests.unit_tests.mock_llm_model import MockLLMResponse, MockToolCall
from tests.unit_tests.plugins.conftest import plugin_env as plugin_env


class ReviewChannel(ToolResultChannel):
    def __init__(self):
        super().__init__()
        self.waiting = asyncio.Event()

    async def wait_for(self, call_id, timeout=None):
        self.waiting.set()
        return await super().wait_for(call_id, timeout)


@pytest.fixture(autouse=True)
def _installed_skills(real_agent_config):
    """The plugin fixture replaces distribution discovery, including Dosi's entry point."""
    from dosi_engine import skills

    from datus.tools.skill_tools.skill_config import SkillConfig

    real_agent_config.skills_config = SkillConfig.from_dict(
        {"directories": ["./.datus/skills", str(skills.directory())]}
    )


def _configure(config, **overrides):
    config.agentic_nodes["research"] = {
        "node_class": "configurable",
        "instructions": "Answer only using supplied evidence.",
        **overrides,
    }
    return config


async def _run(node, message="Research sales"):
    node.input = ConfigurableNodeInput(user_message=message)
    return [action async for action in node.execute_stream()]


@pytest.mark.asyncio
async def test_chat_refreshes_same_name_plugin_capabilities_without_replacing_proxy_invocation(
    real_agent_config, mock_llm_create, plugin_env
):
    from datus.tools.func_tool.sub_agent_task_tool import BUILTIN_SUBAGENT_DESCRIPTIONS
    from datus.tools.proxy.proxy_tool import apply_proxy_tools
    from datus.tools.proxy.tool_result_channel import ToolResultChannel

    config = real_agent_config
    config.agentic_nodes["chat"].update(tools="sub_agent_tools.task", subagents="semantic_modeling")
    node = create_interactive_node(None, config, execution_mode="workflow")
    apply_proxy_tools(node, ["sub_agent_tools.task"], channel=ToolResultChannel())
    tool = next(item for item in node.tools if item.name == "task")
    invoke = tool.on_invoke_tool
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready") for _ in range(3)])

    async def run():
        node.input = create_node_input("Explain the available modeling capabilities.", node)
        return [action async for action in node.execute_stream()]

    try:
        await run()
        assert node.result.success is True, node.result.error
        assert BUILTIN_SUBAGENT_DESCRIPTIONS["semantic_modeling"] in tool.description
        plugin_env(
            "datus-semantic-plugin",
            """manifest_version: 1
agents:
  semantic_modeling:
    description: Author semantic models, ontology concepts and mappings together.
    instructions: Review the requested modeling change.
""",
        )
        config.agentic_nodes["semantic_modeling"] = {
            "node_class": "configurable",
            "source": {"plugin": "datus-semantic-plugin", "agent": "semantic_modeling"},
        }
        await run()
        assert node.result.success is True, node.result.error
        assert tool.description.count("- semantic_modeling:") == 1
        assert (
            "- semantic_modeling: Author semantic models, ontology concepts and mappings together." in tool.description
        )
        child = node.sub_agent_task_tool._create_node("semantic_modeling")
        try:
            assert child.get_node_class_name() == "configurable"
            assert child.spec.description == "Author semantic models, ontology concepts and mappings together."
        finally:
            await child.aclose()
        config.agentic_nodes["semantic_modeling"]["description"] = "Review joint modeling proposals without publishing."
        await run()
        assert node.result.success is True, node.result.error
        assert "- semantic_modeling: Review joint modeling proposals without publishing." in tool.description
        assert next(item for item in node.tools if item.name == "task") is tool
        assert tool.on_invoke_tool is invoke
        assert "task" in node.proxied_tool_names
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_pure_config_runs_without_implicit_tools_or_business_resources(real_agent_config, mock_llm_create):
    config = _configure(real_agent_config)
    mock_llm_create.reset(responses=[MockLLMResponse(content="Supplied evidence is sufficient.")])
    node = create_interactive_node("research", config, execution_mode="workflow")
    try:
        actions = await _run(node)
        assert node.result.success is True, node.result.error
        assert node.result.response == "Supplied evidence is sufficient."
        assert node.tools == []
        assert node.agent_config.services.datasources == {}
        assert config.current_datasource == "california_schools"
        assert actions[-1].output["response"] == node.result.response
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_nightly_proposal_delegate_advertises_its_actual_no_write_capabilities(
    real_agent_config, mock_llm_create
):
    from datus.tools.func_tool.sub_agent_task_tool import BUILTIN_SUBAGENT_DESCRIPTIONS
    from tests.integration.agent.test_configurable_subagent import SEMANTIC_PROPOSAL_CAPABILITIES, _routing_chat

    parent = _routing_chat(real_agent_config)
    child = parent.sub_agent_task_tool._create_node("semantic_modeling")
    try:
        description = next(tool.description for tool in parent.tools if tool.name == "task")
        assert f"- semantic_modeling: {SEMANTIC_PROPOSAL_CAPABILITIES}" in description
        assert BUILTIN_SUBAGENT_DESCRIPTIONS["semantic_modeling"] not in description
        assert child.get_node_class_name() == "configurable"
        assert child.spec.description == SEMANTIC_PROPOSAL_CAPABILITIES
        assert child.spec.tools == []
        assert "no file or data writes" in child.spec.instructions
        proposal = {"status": "proposed", "proposal_id": "modeling-proposal", "summary": "school_count = COUNT(*)"}
        mock_llm_create.reset(responses=[MockLLMResponse(content=json.dumps(proposal))])
        actions = await _run(
            child, "Supplied schema: schools(CDSCode TEXT PRIMARY KEY). Propose school_count = COUNT(*)."
        )
        assert child.result.success is True, child.result.error
        assert child.result.data == proposal
        assert not any(action.role == "tool" for action in actions)
    finally:
        await child.aclose()
        await parent.aclose()


@pytest.mark.asyncio
async def test_selected_sql_tool_runs_against_real_scoped_sqlite(real_agent_config, mock_llm_create):
    config = _configure(
        real_agent_config, tools=["db_tools.execute_sql"], scoped_context={"datasource": "california_schools"}
    )
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                content="Counted the schools.",
                tool_calls=[MockToolCall("execute_sql", {"sql": "SELECT COUNT(*) AS n FROM schools"})],
            )
        ]
    )
    node = create_interactive_node("research", config, execution_mode="workflow")
    try:
        await _run(node)
        assert node.result.success is True, node.result.error
        assert [tool.name for tool in node.tools] == ["execute_sql"]
        output = mock_llm_create.tool_results[0]["output"]
        assert output["success"] == 1, output
        assert int(output["result"]["compressed_data"].splitlines()[-1].split(",")[-1]) > 0
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_missing_resource_declaration_stops_database_access_before_model(real_agent_config, mock_llm_create):
    node = create_interactive_node("research", _configure(real_agent_config, tools=["execute_sql"]))
    try:
        await _run(node)
        assert not node.result.success
        assert "scoped_context.datasource" in node.result.error
        assert mock_llm_create.call_history == []
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_runtime_scope_narrowing_rebinds_real_sql_tools_on_each_turn(
    real_agent_config, mock_llm_create, plugin_env
):
    plugin_env(
        "private",
        """manifest_version: 1
agents:
  research:
    runtime_factory: '{pkg}.runtime:create_runtime'
""",
        files={
            "runtime.py": """
class Runtime:
    def __init__(self, host):
        self.host = host
        self.turns = 0
    def prepare_turn(self, context):
        self.turns += 1
        if self.turns == 1:
            return {"scoped_context": {"tables": "schools"}}
        return {}
    async def finalize(self, result, context):
        checked = await self.host.call_tool("db_tools.execute_sql", {"sql": "SELECT COUNT(*) FROM satscores"})
        return {"host_query": checked, "scope": self.host.scoped_context, "turns": self.turns}
def create_runtime(config, host):
    return Runtime(host)
"""
        },
    )
    config = _configure(
        real_agent_config,
        source={"plugin": "private", "agent": "research"},
        tools=["db_tools.execute_sql"],
        scoped_context={"datasource": "california_schools", "tables": "schools,satscores"},
    )
    mock_llm_create.reset(responses=[MockLLMResponse(content="First"), MockLLMResponse(content="Second")])
    node = create_interactive_node("research", config, execution_mode="workflow")
    try:
        await _run(node)
        first = node.result.model_dump()
        assert first["success"], first["error"]
        assert first["host_query"]["success"] == 0
        assert "outside scoped context" in first["host_query"]["error"]
        assert first["scope"]["tables"] == "schools"
        await _run(node)
        second = node.result.model_dump()
        assert second["success"], second["error"]
        assert second["host_query"]["success"] == 1
        assert second["scope"]["tables"] == "schools,satscores"
        assert second["turns"] == 2
        assert config.agentic_nodes["research"]["scoped_context"]["tables"] == "schools,satscores"
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_factory_input_and_serialization_preserve_agent_name_and_business_result(
    real_agent_config, mock_llm_create
):
    config = _configure(real_agent_config, output={"format": "json"})
    node = create_interactive_node("research", config, node_id="opaque-id", execution_mode="workflow")
    mock_llm_create.reset(responses=[MockLLMResponse(content='{"concepts": ["sale"]}')])
    try:
        node.input = create_node_input("Return concepts", node)
        assert isinstance(node.input, ConfigurableNodeInput)
        await _run(node)
        node.result.__pydantic_extra__["validation"] = {"valid": True}
        restored = Node.from_dict(json.loads(json.dumps(node.to_dict())), config)
        try:
            assert restored.get_node_name() == "research"
            assert restored.result.data == {"concepts": ["sale"]}
            assert restored.result.model_dump()["validation"] == {"valid": True}
        finally:
            await restored.aclose()
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "file_scope, expected_error",
    [
        pytest.param(None, "no local write_file or edit_file", id="no-write-tools"),
        pytest.param(".datus/plans/**", None, id="plans-in-scope"),
        pytest.param("docs/**", "outside scoped_context.project_files", id="docs-only"),
    ],
)
async def test_configurable_input_checks_plan_file_scope(
    real_agent_config, mock_llm_create, file_scope, expected_error
):
    overrides = (
        {"tools": ["filesystem_tools.write_file"], "scoped_context": {"project_files": [file_scope]}}
        if file_scope
        else {}
    )
    config = _configure(real_agent_config, **overrides)
    node = create_interactive_node("research", config, execution_mode="workflow")
    plan_dir = Path(node._resolve_workspace_root()) / ".datus" / "plans"
    mock_llm_create.reset(responses=[MockLLMResponse(content="I'll prepare a plan.")])
    node.input = create_node_input("Plan an analysis", node, plan_mode=True)
    try:
        actions = [action async for action in node.execute_stream()]
        assert node.input.plan_mode is True
        tool_names = {tool.name for tool in node.tools}
        assert "confirm_plan" in tool_names
        assert ("write_file" in tool_names) == (file_scope is not None)
        if expected_error is None:
            assert node.is_in_plan_mode()
            assert Path(node.plan_file_path).is_file()
        else:
            assert (actions[-1].action_type, actions[-1].status) == ("error", ActionStatus.FAILED)
            assert expected_error in actions[-1].output["error"]
            assert not node.is_in_plan_mode()
            assert mock_llm_create.call_history == []
            assert list(plan_dir.glob("*.md")) == []
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_malformed_native_arguments_return_retryable_tool_error(real_agent_config, mock_llm_create):
    from agents.tool_context import ToolContext

    config = _configure(
        real_agent_config,
        tools=["db_tools.execute_sql"],
        scoped_context={"datasource": real_agent_config.current_datasource},
    )
    node = create_interactive_node("research", config, execution_mode="workflow")
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready.")])
    try:
        await _run(node)
        tool = next(item for item in node.tools if item.name == "execute_sql")
        arguments = '{"sql":"SELECT 1"'
        context = ToolContext(context=None, tool_name=tool.name, tool_call_id="repaired", tool_arguments=arguments)
        node._prepare_turn_tools()
        hooks = node._compose_hooks()

        await hooks.on_tool_start(context, None, tool)
        result = await tool.on_invoke_tool(context, context.tool_arguments)
        assert result["success"] == 0
        assert "Retry the tool" in result["error"]

        valid = ToolContext(
            context=None,
            tool_name=tool.name,
            tool_call_id="valid",
            tool_arguments='{"sql":"SELECT 1"}',
        )
        await hooks.on_tool_start(valid, None, tool)
        actual = await tool.on_invoke_tool(valid, valid.tool_arguments)
        assert actual["success"] == 1
    finally:
        await node.aclose()


_RUNTIME = """
class Runtime:
    def __init__(self, config, host):
        self.events = []
        self.host = host
        self.close_path = config["close_path"]
    def prepare_turn(self, context):
        self.events.append(context["input"]["user_message"])
        return {"instructions": "Current count: " + str(len(self.events)),
                "tool_bindings": {"research_tools.remember": self.remember}}
    def remember(self, value):
        self.events.append(value)
        return {"events": list(self.events)}
    async def finalize(self, result, context):
        return {"business": {"events": list(self.events)}}
    def close(self):
        from pathlib import Path
        path = Path(self.close_path)
        with path.open("a") as stream:
            stream.write("closed\\n")
def create_runtime(config, host):
    return Runtime(config, host)
"""


@pytest.mark.asyncio
async def test_private_runtime_state_is_shared_with_callbacks_but_isolated_between_nodes(
    real_agent_config, mock_llm_create, plugin_env, tmp_path
):
    close_path = tmp_path / "runtime-closed.txt"
    plugin_env(
        "private",
        """
manifest_version: 1
agents:
  research:
    instructions: Research supplied concepts.
    runtime_factory: '{pkg}.runtime:create_runtime'
    tool_definitions:
      - tool_id: research_tools.remember
        description: Remember supplied evidence.
        access: read
        input_schema:
          type: object
          properties:
            value: {type: string}
          required: [value]
          additionalProperties: false
""",
        files={"runtime.py": _RUNTIME},
    )
    config = _configure(
        real_agent_config,
        source={"plugin": "private", "agent": "research"},
        runtime_config={"close_path": str(close_path)},
    )
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(content="One", tool_calls=[MockToolCall("remember", {"value": "sale"})]),
            MockLLMResponse(content="Two"),
            MockLLMResponse(content="Other"),
        ]
    )
    first = create_interactive_node("research", config, execution_mode="workflow")
    second = create_interactive_node("research", config, execution_mode="workflow")
    # Read effects do not automatically grant a publisher's category. The
    # operator explicitly authorizes this installed plugin in the normal profile.
    from datus.tools.permission.permission_config import PermissionLevel, PermissionRule

    for node in (first, second):
        node.permission_manager.global_config.rules.append(
            PermissionRule(tool="research_tools", pattern="remember", permission=PermissionLevel.ALLOW)
        )
    try:
        await _run(first, "First")
        assert first.result.success is True, first.result.error
        assert first.result.model_dump()["business"]["events"] == ["First", "sale"]
        await _run(first, "Continue")
        assert "Current count: 3" in mock_llm_create.call_history[-1]["instruction"]
        await _run(second, "Separate")
        assert first.result.model_dump()["business"]["events"] == ["First", "sale", "Continue"]
        assert second.result.model_dump()["business"]["events"] == ["Separate"]
        assert not close_path.exists()
    finally:
        await first.aclose()
        await first.aclose()
        await second.aclose()
    assert close_path.read_text().splitlines() == ["closed", "closed"]


@pytest.mark.asyncio
async def test_skill_selection_does_not_implicitly_grant_other_skills_or_file_tools(real_agent_config, mock_llm_create):
    root = Path(real_agent_config.project_root) / ".datus" / "skills"
    for name in ("selected", "other"):
        directory = root / name
        directory.mkdir(parents=True)
        (directory / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Research guidance.\n---\nUse the {name} research rules.\n"
        )
    config = _configure(real_agent_config, skills=["selected"])
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                content="Done",
                tool_calls=[
                    MockToolCall("load_skill", {"skill_name": "other"}),
                    MockToolCall("load_skill", {"skill_name": "selected"}),
                ],
            )
        ]
    )
    node = create_interactive_node("research", config, execution_mode="workflow")
    try:
        await _run(node)
        assert node.result.success is True, node.result.error
        assert [tool.name for tool in node.tools] == ["load_skill"]
        assert mock_llm_create.tool_results[0]["output"]["success"] == 0
        assert "selected research rules" in mock_llm_create.tool_results[1]["output"]["result"]
    finally:
        await node.aclose()


@pytest.mark.parametrize("source,expected", [("vscode", False), ("web", True)])
def test_scoped_file_tool_resolves_search_feedback_at_construction(
    real_agent_config, mock_llm_create, source, expected
):
    config = _configure(real_agent_config)
    config._client_source = source
    node = create_interactive_node("research", config, execution_mode="workflow")
    assert node._make_filesystem_tool().report_search_paths is expected
    assert node._make_filesystem_tool(report_search_paths=not expected).report_search_paths is not expected


@pytest.mark.asyncio
async def test_selected_skill_reference_can_be_read_with_an_explicit_file_resource(real_agent_config, mock_llm_create):
    skill = Path(real_agent_config.project_root) / ".datus" / "skills" / "selected"
    (skill / "references").mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: selected\ndescription: Research rules.\n---\nRead references/rules.md for the review rules.\n"
    )
    (skill / "references" / "rules.md").write_text("Compare revenue with the preceding fiscal quarter.")
    config = _configure(
        real_agent_config,
        skills=["selected"],
        tools=["filesystem_tools.read_file", "filesystem_tools.glob", "filesystem_tools.grep"],
        scoped_context={"project_files": [".datus/skills/selected/references/**"]},
    )
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                content="Reviewed the rules",
                tool_calls=[
                    MockToolCall("load_skill", {"skill_name": "selected"}),
                    MockToolCall("read_file", {"path": ".datus/skills/selected/references/rules.md"}),
                    MockToolCall("glob", {"path": str(skill), "pattern": "SKILL.md"}),
                    MockToolCall("grep", {"path": str(skill), "pattern": "Research rules"}),
                ],
            )
        ]
    )
    node = create_interactive_node("research", config, execution_mode="workflow")
    try:
        await _run(node)
        assert node.result.success is True, node.result.error
        loaded = mock_llm_create.tool_results[1]["output"]
        assert loaded["success"] == 1, loaded
        assert "preceding fiscal quarter" in str(loaded["result"])
        expected = ".datus/skills/selected/SKILL.md"
        assert mock_llm_create.tool_results[2]["output"]["result"]["files"] == [expected]
        matches = mock_llm_create.tool_results[3]["output"]["result"]["matches"]
        assert [row["file"] for row in matches] == [expected]
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("profile,allowed", [("auto", True), ("normal", False)])
async def test_finalize_host_io_uses_the_same_caller_permissions_and_resource_selection(
    real_agent_config, mock_llm_create, plugin_env, profile, allowed
):
    from datus.tools.permission.profiles import get_profile

    plugin_env(
        "private",
        """
manifest_version: 1
agents:
  research:
    runtime_factory: '{pkg}.runtime:create_runtime'
""",
        files={
            "runtime.py": """
class Runtime:
    def __init__(self, host):
        self.host = host
    async def finalize(self, result, context):
        written = await self.host.call_tool("filesystem_tools.write_file", {
            "path": "public/output.txt", "content": result["response"]
        })
        if not written["success"]:
            raise ValueError(written["error"])
        return {"artifact": "public/output.txt"}
def create_runtime(config, host):
    return Runtime(host)
"""
        },
    )
    config = _configure(
        real_agent_config,
        source={"plugin": "private", "agent": "research"},
        tools=["filesystem_tools.write_file"],
        scoped_context={"project_files": ["public/**"]},
    )
    config.active_profile_name = profile
    config.permissions_config = get_profile(profile)
    mock_llm_create.reset(responses=[MockLLMResponse(content="Reviewed sales.")])
    node = create_interactive_node("research", config, execution_mode="workflow")
    try:
        await _run(node)
        artifact = Path(config.project_root) / "public" / "output.txt"
        assert node.result.success is allowed, node.result.error
        assert artifact.exists() is allowed
        if allowed:
            assert artifact.read_text() == "Reviewed sales."
            assert node.result.model_dump()["artifact"] == "public/output.txt"
        else:
            assert "permission" in node.result.error.lower()
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_invalid_json_output_fails_instead_of_claiming_a_structured_result(
    real_agent_config, mock_llm_create, plugin_env
):
    plugin_env(
        "private",
        """manifest_version: 1
agents:
  research:
    instructions: Return the structured result.
    output:
      format: json
""",
    )
    node = create_interactive_node(
        "research",
        _configure(
            real_agent_config,
            tools=["list_existing_osi_semantic_models"],
            scoped_context={
                "datasource": real_agent_config.current_datasource,
                "project_files": ["subject/semantic_models/**"],
            },
            source={"plugin": "private", "agent": "research"},
        ),
    )
    mock_llm_create.reset(responses=[MockLLMResponse(content="This is not JSON")])
    try:
        await _run(node)
        assert not node.result.success
        assert node.result.data is None
        assert "Expecting value" in node.result.error
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_cancelled_model_does_not_finalize_and_owner_can_release_runtime(
    real_agent_config, mock_llm_create, plugin_env, tmp_path, monkeypatch
):
    closed = tmp_path / "closed.txt"
    finalized = tmp_path / "finalized.txt"
    plugin_env(
        "private",
        """
manifest_version: 1
agents:
  research:
    runtime_factory: '{pkg}.runtime:create_runtime'
""",
        files={
            "runtime.py": """
class Runtime:
    def __init__(self, config):
        self.config = config
    def finalize(self, result, context):
        from pathlib import Path
        Path(self.config["finalized"]).write_text("finalized")
    async def close(self):
        from pathlib import Path
        Path(self.config["closed"]).write_text("closed")
def create_runtime(config, host):
    return Runtime(config)
"""
        },
    )
    config = _configure(
        real_agent_config,
        source={"plugin": "private", "agent": "research"},
        runtime_config={"closed": str(closed), "finalized": str(finalized)},
    )
    entered = asyncio.Event()
    release = asyncio.Event()

    async def model_stream(**kwargs):
        entered.set()
        await release.wait()
        if False:
            yield

    monkeypatch.setattr(mock_llm_create, "generate_with_tools_stream", model_stream)
    node = create_interactive_node("research", config, execution_mode="workflow")
    execution = asyncio.create_task(_run(node))
    try:
        await entered.wait()
        execution.cancel()
        with pytest.raises(asyncio.CancelledError):
            await execution
    finally:
        release.set()
        await node.aclose()
    assert not finalized.exists()
    assert closed.read_text() == "closed"


@pytest.mark.asyncio
@pytest.mark.parametrize("success", [True, False])
async def test_task_route_and_result_preserve_generic_business_fields(real_agent_config, mock_llm_create, success):
    from datus.tools.func_tool.sub_agent_task_tool import SubAgentTaskTool

    config = _configure(real_agent_config, description="Review selected concepts")
    task_tool = SubAgentTaskTool(config)
    assert "research" in task_tool._get_available_types()
    assert "Review selected concepts" in task_tool._build_task_description()
    node = task_tool._create_node("research")
    try:
        assert node.get_node_class_name() == "configurable"
        assert node._is_subagent is True
        input_data = task_tool._build_node_input(node, "Review concepts")
        assert isinstance(input_data, ConfigurableNodeInput)
        business = {"validation": {"concepts": [{"name": "sales", "valid": False}]}}
        output = {"success": success, "response": "Reviewed", **business}
        if not success:
            output["error"] = "Business validation failed"
        result = task_tool._convert_to_func_result(output, session_id=node.session_id, subagent_type="research")
        assert result.success == int(success)
        assert result.result["validation"] == business["validation"]
        assert result.result["type"] == "research"
        assert result.result["session_id"] == node.session_id
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("deny_discovery", [False, True])
async def test_unselected_semantic_model_guidance_uses_available_tools(
    real_agent_config, mock_llm_create, deny_discovery
):
    from datus.agent.node.stream_run_context import StreamRunContext
    from datus.schemas.action_history import ActionHistoryManager
    from datus.tools.permission.permission_config import PermissionConfig, PermissionRule

    config = _configure(
        real_agent_config,
        tools=["list_existing_osi_semantic_models", "upsert_osi_datasets", "write_semantic_model_plan_file"],
        scoped_context={
            "datasource": real_agent_config.current_datasource,
            "project_files": ["subject/semantic_models/**", ".datus/semantic-model-plans/**"],
        },
    )
    config.permissions_config = PermissionConfig(
        default_permission="allow",
        rules=[PermissionRule(tool="semantic_tools", pattern="list_existing_osi_semantic_models", permission="deny")]
        if deny_discovery
        else [],
    )
    config.workflow_permission_profile = "normal"
    node = create_interactive_node("research", config, execution_mode="workflow")
    try:
        node.input = create_node_input("Inspect the selected semantic model.", node)
        await node._before_stream(StreamRunContext(node.input, ActionHistoryManager()))
        with pytest.raises(RuntimeError) as error:
            await node._host.semantic_authoring.snapshot()
        assert "Supply the exact model path" in str(error.value)
        assert ("list_existing_osi_semantic_models" in str(error.value)) is not deny_discovery
        saved = node.semantic_plan_file_tool.write_semantic_model_plan_file("schools", {"summary": "Review schools"})
        assert saved.success == 1, saved.error
        plan = json.loads((Path(config.project_root) / saved.result["path"]).read_text())
        assert plan["plan"]["model_file"].endswith("/schools.yml")
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_draft", [False, True])
async def test_semantic_host_reads_committed_plan_within_current_file_scope(
    real_agent_config, mock_llm_create, use_draft
):
    from datus.agent.semantic_authoring_draft import SemanticAuthoringDraft
    from datus.schemas.agent_models import ScopedContext
    from tests.unit_tests.semantic_plan_support import plan_writer

    config = _configure(
        real_agent_config,
        tools=["list_existing_osi_semantic_models", "write_semantic_model_plan_file", "read_file"],
        scoped_context={
            "datasource": real_agent_config.current_datasource,
            "project_files": ["subject/semantic_models/**", ".datus/semantic-model-plans/**"],
        },
    )
    node = create_interactive_node("research", config, execution_mode="workflow")
    try:
        if use_draft:
            node._semantic_draft = SemanticAuthoringDraft(node.execution_scope)
            node._semantic_authoring_session = None
        session = node._get_semantic_authoring_session()
        writer = session.semantic_plan_file_tool
        rejected = writer.write_semantic_model_plan_file(
            "sales", {"field_decisions": [{"dataset": "orders", "field": "amount"}]}
        )
        assert rejected.success == 0
        assert "unplanned dataset" in rejected.error
        saved = writer.commit(writer.prepare("sales", {"summary": "Review sales"}))
        assert saved.success == 1, saved.error
        path = saved.result["path"]
        read = session.filesystem_func_tool.read_file(path)
        assert read.success == 1, read.error
        assert json.loads(read.result)["plan"]["summary"] == "Review sales"
        foreign = plan_writer(node.execution_scope.root).write_semantic_model_plan_file(
            "sales", {"summary": "Private plan"}
        )
        assert foreign.success == 1, foreign.error
        fs = session.filesystem_func_tool
        assert fs.read_file(foreign.result["path"]).success == 0
        files = fs.glob("**/semantic-model-plan.json")
        matches = fs.grep("Private plan")
        assert files.success == matches.success == 1
        assert foreign.result["path"] not in files.result["files"]
        assert matches.result["matches"] == []
        node.execution_scope.prepare(ScopedContext(project_files=["subject/**"]))
        assert not session.filesystem_func_tool.read_file(path).success
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("accept", [False, True])
async def test_rebuilt_plan_tool_preserves_web_review_across_turns(real_agent_config, mock_llm_create, accept):
    from types import SimpleNamespace

    from datus.agent.node.stream_run_context import StreamRunContext
    from datus.schemas.action_history import ActionHistoryManager
    from datus.tools.proxy.semantic_plan_review import apply_semantic_plan_review

    node = create_interactive_node(
        "research",
        _configure(
            real_agent_config,
            tools=["semantic_tools.write_semantic_model_plan_file"],
            scoped_context={
                "datasource": real_agent_config.current_datasource,
                "project_files": [".datus/semantic-model-plans/**"],
            },
        ),
        execution_mode="workflow",
    )
    node.tool_channel = ReviewChannel()
    # The API attaches review before prepare_turn mounts configurable tools.
    apply_semantic_plan_review(node)
    try:
        accepted_paths = set()
        for turn in range(2):
            node.input = ConfigurableNodeInput(user_message="Review a semantic plan")
            await node._before_stream(StreamRunContext(node.input, ActionHistoryManager()))
            tool = next(tool for tool in node.tools if tool.name == "write_semantic_model_plan_file")
            call_id = f"plan-review-{turn}"
            node.tool_channel.waiting.clear()
            running = asyncio.create_task(
                tool.on_invoke_tool(
                    SimpleNamespace(tool_call_id=call_id),
                    json.dumps({"model_name": "schools", "plan_json": {"summary": f"Plan {turn}"}}),
                )
            )
            try:
                await asyncio.wait_for(node.tool_channel.waiting.wait(), timeout=2)
                preview = node.tool_review_previews[call_id]
                path = Path(real_agent_config.project_root) / preview["filePath"]
                baseline = path.read_text() if path.exists() else ""
                assert baseline == preview["oldText"]
                await node.tool_channel.publish(
                    call_id,
                    {"success": int(accept), "result": {"review_status": "accepted" if accept else "cancelled"}},
                )
                result = await asyncio.wait_for(running, timeout=2)
                assert result["success"] == 1, result
                if accept:
                    assert result["result"]["review_status"] == "accepted"
                    assert result["result"]["revision"] == turn + 1
                    accepted_paths.add(result["result"]["path"])
                    assert path.read_text() == preview["newText"]
                else:
                    assert result["result"]["review_status"] == "cancelled"
                    assert not path.exists()
            finally:
                running.cancel()
                await asyncio.gather(running, return_exceptions=True)
        assert len(accepted_paths) == int(accept)
    finally:
        await node.aclose()


@pytest.fixture
def ops_case_model(real_agent_config):
    root = Path(real_agent_config.project_root)
    path = root / "subject" / "semantic_models" / real_agent_config.current_datasource / "fieldit_market_repair.yml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        """version: 0.2.0.dev0
name: fieldit_market_repair
datasets:
  - name: ops_case_detail
    source: main.schools
    fields:
      - name: IfWorkorder
        expression:
          dialects: [{dialect: ANSI_SQL, expression: CDSCode}]
metrics:
  - name: ops_case_num
    description: Live case count
    expression:
      dialects: [{dialect: ANSI_SQL, expression: COUNT(ops_case_detail.IfWorkorder)}]
"""
    )
    return path


@pytest.mark.asyncio
@pytest.mark.parametrize("use_draft", [False, True])
async def test_review_incremental_plan_against_selected_model(
    real_agent_config, mock_llm_create, ops_case_model, use_draft
):
    from types import SimpleNamespace

    from datus.agent.node.stream_run_context import StreamRunContext
    from datus.agent.semantic_authoring_draft import SemanticAuthoringDraft
    from datus.schemas.action_history import ActionHistoryManager
    from datus.schemas.agent_models import ScopedContext
    from datus.tools.permission.profiles import get_profile
    from datus.tools.proxy.semantic_plan_review import apply_semantic_plan_review
    from tests.unit_tests.semantic_plan_support import plan_writer

    model = ops_case_model
    root = Path(real_agent_config.project_root)
    relative = model.relative_to(root).as_posix()
    if use_draft:
        real_agent_config.active_profile_name = "dangerous"
        real_agent_config.permissions_config = get_profile("dangerous")
    node = create_interactive_node(
        "research",
        _configure(
            real_agent_config,
            tools=[
                "write_semantic_model_plan_file",
                "read_file",
                "upsert_osi_metrics",
            ],
            scoped_context={
                "datasource": real_agent_config.current_datasource,
                "project_files": [relative, ".datus/semantic-model-plans/**"],
            },
        ),
        execution_mode="workflow",
    )
    node.tool_channel = ReviewChannel()
    try:
        if use_draft:
            node._semantic_draft = SemanticAuthoringDraft(node.execution_scope)
            draft_model = node._semantic_draft.root / relative
            draft_model.write_text(model.read_text().replace("Live case count", "Draft case count"))
            draft_before_review = draft_model.read_bytes(), draft_model.stat().st_mtime_ns
        await node._refresh_native_tools()
        node.tools = list(node._native_tools)
        apply_semantic_plan_review(node)
        session = node._get_semantic_authoring_session()

        proposal = {
            "field_decisions": [{"dataset": "ops_case_detail", "field": "IfWorkorder", "role": "dimension"}],
            "metrics": [{"name": "rolling_case_count", "kind": "window", "depends_on": ["ops_case_num"]}],
        }
        tool = next(tool for tool in node.tools if tool.name == "write_semantic_model_plan_file")
        running = asyncio.create_task(
            tool.on_invoke_tool(
                SimpleNamespace(tool_call_id="incremental-plan"),
                json.dumps({"model_name": model.stem, "plan_json": proposal, "semantic_model_file": str(model)}),
            )
        )
        waiting = asyncio.create_task(node.tool_channel.waiting.wait())
        try:
            await asyncio.wait((running, waiting), timeout=5, return_when=asyncio.FIRST_COMPLETED)
            assert waiting.done(), running.result() if running.done() else "Review did not start"
            preview = node.tool_review_previews["incremental-plan"]
            assert not (root / preview["filePath"]).exists()
            await node.tool_channel.publish("incremental-plan", {"success": 1})
            saved = await asyncio.wait_for(running, timeout=5)
            assert saved["success"] == 1, saved
        finally:
            waiting.cancel()
            running.cancel()
            await asyncio.gather(waiting, running, return_exceptions=True)

        path = saved["result"]["path"]
        fs = session.filesystem_func_tool
        read = fs.read_file(path)
        assert read.success == 1, read.error
        graph = json.loads(read.result)
        objects = {item["id"]: item for item in graph["nodes"]}
        assert graph["plan"]["model_file"] == relative
        assert graph == json.loads(preview["newText"])
        assert objects["metric:ops_case_num"]["detail"]["definition"] == (
            "Draft case count" if use_draft else "Live case count"
        )
        assert objects["dataset:ops_case_detail"]["detail"]["source_tables"] == ["main.schools"]
        assert any(
            edge["source"] == "metric:ops_case_num" and edge["target"] == "metric:rolling_case_count"
            for edge in graph["edges"]
        )
        foreign = plan_writer(root, model.stem, chat_id="foreign", model_path=model).write_semantic_model_plan_file(
            model.stem, {"summary": "Private foreign plan"}
        )
        assert foreign.success == 1, foreign.error
        assert fs.read_file(foreign.result["path"]).success == 0
        assert fs.glob("**/semantic-model-plan.json").result["files"] == [path]
        assert fs.grep("Private foreign plan").result["matches"] == []

        if use_draft:
            assert (draft_model.read_bytes(), draft_model.stat().st_mtime_ns) == draft_before_review
            await node._publish_semantic_draft({"expected_revision": session.snapshot()["artifact_sha256"]})
            live_session = node._get_semantic_authoring_session()
            assert live_session.semantic_plan_file_tool is session.semantic_plan_file_tool
            assert live_session.osi_target_state.selected_path == str(model)
            published_read = live_session.filesystem_func_tool.read_file(path)
            assert published_read.success == 1, published_read.error
            assert json.loads(published_read.result) == graph
            await node._call_semantic_authoring("reconcile_artifact")
            await node._call_semantic_authoring("complete")
            recorded = json.loads((root / path).read_text())
            assert recorded["plan"]["execution"] == "completed"
            applied = {item["id"]: item for item in recorded["applied"]["nodes"]}
            assert applied["metric:ops_case_num"]["detail"]["definition"] == "Draft case count"
        else:
            model.write_text(model.read_text().replace("Live case count", "Updated case count"))
            node.input = ConfigurableNodeInput(user_message="Review the updated case model")
            await node._before_stream(StreamRunContext(node.input, ActionHistoryManager()))
            assert session.filesystem_func_tool.read_file(path).success == 0
            revised = session.semantic_plan_file_tool.prepare(model.stem, proposal)
            assert (revised.path, revised.revision) == (path, 2)
            updated = {item["id"]: item for item in json.loads(revised.new_text)["nodes"]}
            assert updated["metric:ops_case_num"]["detail"]["definition"] == "Updated case count"

        node.execution_scope.prepare(ScopedContext(project_files=[".datus/semantic-model-plans/**"]))
        try:
            active_session = node._get_semantic_authoring_session()
            rejected = active_session.semantic_plan_file_tool.write_semantic_model_plan_file(model.stem, proposal)
            assert rejected.success == 0
            assert "outside scoped_context.project_files" in rejected.error
            assert active_session.filesystem_func_tool.read_file(path).success == 0
        finally:
            node.execution_scope.prepare(None)
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_failed_draft_publish_keeps_plan_review_open(real_agent_config, mock_llm_create, ops_case_model):
    from datus.agent.semantic_authoring_draft import SemanticAuthoringDraft

    model = ops_case_model
    root = Path(real_agent_config.project_root)
    relative = model.relative_to(root).as_posix()
    node = create_interactive_node(
        "research",
        _configure(
            real_agent_config,
            tools=["list_existing_osi_semantic_models", "bind_osi_semantic_model_target"],
            scoped_context={
                "datasource": real_agent_config.current_datasource,
                "project_files": [relative, ".datus/semantic-model-plans/**"],
            },
        ),
        execution_mode="workflow",
    )
    try:
        node._semantic_draft = SemanticAuthoringDraft(node.execution_scope)
        session = node._get_semantic_authoring_session()
        assert session.list_existing_osi_semantic_models().success == 1
        bound = session.bind_osi_semantic_model_target(semantic_model_name=model.stem)
        assert bound.success == 1, bound.error
        writer = session.semantic_plan_file_tool
        proposal = writer.prepare(model.stem, {"summary": "Accept after a failed publish"})

        with pytest.raises(ValueError, match="semantic model changed after joint validation"):
            await node._publish_semantic_draft({"expected_revision": "stale-revision"})

        accepted = await writer.commit_review(proposal)
        assert accepted.success == 1, accepted.error
        assert (root / proposal.path).read_text() == proposal.new_text
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("transition", ["publish", "close", "next-turn", "next-turn-with-outage", "stream-cancel"])
async def test_draft_transition_waits_for_accepted_plan(
    real_agent_config, mock_llm_create, ops_case_model, monkeypatch, transition
):
    from threading import Event

    from datus.agent.node.agentic_node import AgenticNode
    from datus.agent.node.stream_run_context import StreamRunContext
    from datus.agent.semantic_authoring_draft import SemanticAuthoringDraft
    from datus.schemas.action_history import ActionHistoryManager
    from datus.tools.func_tool import semantic_plan_file_tools

    model = ops_case_model
    root = Path(real_agent_config.project_root)
    relative = model.relative_to(root).as_posix()
    node = create_interactive_node(
        "research",
        _configure(
            real_agent_config,
            tools=["list_existing_osi_semantic_models", "bind_osi_semantic_model_target"],
            scoped_context={
                "datasource": real_agent_config.current_datasource,
                "project_files": [relative, ".datus/semantic-model-plans/**"],
            },
        ),
        execution_mode="workflow",
    )
    release = Event()
    accepting = transitioning = stream = None
    parent_closed = asyncio.Event()
    outage = transition == "next-turn-with-outage"

    async def parent_stream(_node, _manager):
        try:
            yield "plan review"
        finally:
            parent_closed.set()

    try:
        draft = node._semantic_draft = SemanticAuthoringDraft(node.execution_scope)
        session = node._get_semantic_authoring_session()
        assert session.list_existing_osi_semantic_models().success == 1
        bound = session.bind_osi_semantic_model_target(semantic_model_name=model.stem)
        assert bound.success == 1, bound.error
        expected_revision = session.snapshot()["artifact_sha256"]
        writer = session.semantic_plan_file_tool
        proposal = writer.prepare(model.stem, {"summary": "Accepted before transition"})
        destination = root / proposal.path
        commit = writer.commit
        write_text = semantic_plan_file_tools.atomic_write_text
        started = asyncio.Event()
        loop = asyncio.get_running_loop()

        def delayed_commit(prepared):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5), "Test did not release the commit worker"
            assert draft.root.exists()
            return commit(prepared)

        rollback = node._rollback_authoring
        rollbacks_with_saved_plan = []

        def observe_rollback():
            rollbacks_with_saved_plan.append(destination.is_file())
            rollback()

        def write_with_outage(path, content):
            if outage and path == destination and '"execution"' in content:
                raise OSError("Temporary plan receipt outage")
            write_text(path, content)

        monkeypatch.setattr(writer, "commit", delayed_commit)
        monkeypatch.setattr(node, "_rollback_authoring", observe_rollback)
        monkeypatch.setattr(semantic_plan_file_tools, "atomic_write_text", write_with_outage)
        if transition == "stream-cancel":
            monkeypatch.setattr(AgenticNode, "execute_stream", parent_stream)
            stream = node.execute_stream()
            await anext(stream)
        accepting = asyncio.create_task(writer.commit_review(proposal))
        await asyncio.wait_for(started.wait(), timeout=5)
        if transition == "publish":
            operation = node._publish_semantic_draft({"expected_revision": expected_revision})
        elif transition == "close":
            operation = node.aclose()
        elif transition in {"next-turn", "next-turn-with-outage"}:
            node.input = ConfigurableNodeInput(user_message="Start the next modeling turn")
            operation = node._before_stream(StreamRunContext(node.input, ActionHistoryManager()))
        else:
            accepting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await accepting
            operation = stream.aclose()
        transitioning = asyncio.create_task(operation)
        await asyncio.sleep(0)
        assert parent_closed.is_set() is (transition == "stream-cancel")
        if transition == "stream-cancel":
            transitioning.cancel()
            await asyncio.sleep(0)
        assert not transitioning.done()
        assert not rollbacks_with_saved_plan
        assert not draft.published
        assert draft.root.exists()

        release.set()
        if transition == "stream-cancel":
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(transitioning, timeout=5)
        else:
            accepted = await asyncio.wait_for(accepting, timeout=5)
            assert accepted.success == 1, accepted.error
            await asyncio.wait_for(transitioning, timeout=5)
        if transition == "publish":
            assert destination.read_text() == proposal.new_text
            assert model.read_bytes() == draft.published[relative]
        else:
            initial_outcome = json.loads(destination.read_text())["plan"].get("execution")
            assert initial_outcome == (None if outage else "not_applied")
            if outage:
                outage = False
                await node._before_stream(StreamRunContext(node.input, ActionHistoryManager()))
            assert json.loads(destination.read_text())["plan"]["execution"] == "not_applied"
            assert rollbacks_with_saved_plan == [True]
            assert draft.root.exists() is (transition == "stream-cancel")
    finally:
        release.set()
        for task in (accepting, transitioning):
            if task is not None:
                await asyncio.gather(task, return_exceptions=True)
        if stream is not None:
            await stream.aclose()
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_first", [False, True])
async def test_published_draft_retries_failed_restoration_on_next_turn(
    real_agent_config, mock_llm_create, ops_case_model, monkeypatch, fail_first
):
    from unittest.mock import Mock

    from datus.agent import semantic_authoring_draft
    from datus.agent.node.stream_run_context import StreamRunContext
    from datus.schemas.action_history import ActionHistoryManager

    model = ops_case_model
    baseline = model.read_bytes()
    relative = model.relative_to(real_agent_config.project_root).as_posix()
    node = create_interactive_node(
        "research",
        _configure(
            real_agent_config,
            tools=["list_existing_osi_semantic_models", "bind_osi_semantic_model_target"],
            scoped_context={"datasource": real_agent_config.current_datasource, "project_files": [relative]},
        ),
        execution_mode="workflow",
    )
    try:
        draft = node._semantic_draft = semantic_authoring_draft.SemanticAuthoringDraft(node.execution_scope)
        published = baseline.replace(b"Live case count", b"Published case count")
        (draft.root / relative).write_bytes(published)
        session = node._get_semantic_authoring_session()
        assert session.list_existing_osi_semantic_models().success == 1
        bound = session.bind_osi_semantic_model_target(semantic_model_name=model.stem)
        assert bound.success == 1, bound.error
        await node._publish_semantic_draft({"expected_revision": session.snapshot()["artifact_sha256"]})
        published_bytes = model.read_bytes()
        assert b"Published case count" in published_bytes
        live_session = node._get_semantic_authoring_session()
        database = live_session.db_func_tool
        close = Mock(wraps=database.close)
        monkeypatch.setattr(database, "close", close)

        write_bytes = semantic_authoring_draft.atomic_write_bytes

        def fail_restore(path, content):
            if path == model:
                raise OSError("Temporary storage outage")
            write_bytes(path, content)

        node.input = ConfigurableNodeInput(user_message="Start the next modeling turn")
        ctx = StreamRunContext(node.input, ActionHistoryManager())
        if fail_first:
            with monkeypatch.context() as fault:
                fault.setattr(semantic_authoring_draft, "atomic_write_bytes", fail_restore)
                with pytest.raises(OSError, match="Recovery remains pending"):
                    await node._before_stream(ctx)
        assert model.read_bytes() == published_bytes
        assert live_session.osi_target_state.artifact_snapshot_path == str(model)
        assert live_session.osi_target_state.artifact_snapshot_content == baseline
        assert draft.published[relative] == published_bytes
        await node._before_stream(ctx)
        assert close.call_count == (2 if fail_first else 1)
        assert model.read_bytes() == baseline
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["reverted-to-baseline", "legacy-unpublished", "stale-delivery", "plugin-only"])
async def test_unpublished_semantic_draft_finalizes_once_and_releases_snapshot(
    real_agent_config, mock_llm_create, plugin_env, monkeypatch, case
):
    from unittest.mock import Mock

    from datus.agent.semantic_authoring_draft import SemanticAuthoringDraft
    from datus.agent.semantic_authoring_session import SemanticAuthoringSession
    from datus.tools.permission.profiles import get_profile

    reverted = case == "reverted-to-baseline"
    formal_delivery = case in {"stale-delivery", "plugin-only"}
    plugin_env(
        "private",
        """manifest_version: 1
agents:
  research:
    runtime_factory: '{pkg}.runtime:create_runtime'
""",
        files={
            "runtime.py": """
class Runtime:
    def __init__(self, config, host):
        self.config = config
        self.authoring = host.semantic_authoring

    async def prepare_turn(self, context):
        await self.authoring.begin_draft()

    def draft_state(self):
        if self.config.get("plugin_only"):
            return {"draft_id": "ontology-revision", "has_changes": True}
        return {"draft_id": None, "has_changes": False}

    async def finalize(self, result, context):
        state = await self.authoring.state()
        return {"success": not state["net_changed"], "draft_state": state}

def create_runtime(config, host):
    return Runtime(config, host)
"""
        },
    )
    datasource = real_agent_config.current_datasource
    relative = f"subject/semantic_models/{datasource}/schools.yml"
    model = Path(real_agent_config.project_root) / relative
    model.parent.mkdir(parents=True, exist_ok=True)
    baseline = b"""version: 0.3.0.dev0
name: schools
description: Original description
datasets:
  - name: schools
    source: main.schools
    fields:
      - name: CDSCode
        expression:
          dialects: [{dialect: ANSI_SQL, expression: CDSCode}]
"""
    model.write_bytes(baseline)
    real_agent_config.permissions_config = get_profile("dangerous")
    real_agent_config.active_profile_name = "dangerous"
    tools = ["list_existing_osi_semantic_models", "bind_osi_semantic_model_target", "filesystem_tools.edit_file"]
    if formal_delivery:
        tools.append("submit_semantic_delivery")
    node = create_interactive_node(
        "research",
        _configure(
            real_agent_config,
            source={"plugin": "private", "agent": "research"},
            tools=tools,
            runtime_config={"plugin_only": case == "plugin-only"},
            scoped_context={"datasource": datasource, "project_files": [relative]},
        ),
    )
    reply = "The original description is still in place." if reverted else "I edited the description."
    calls = [
        MockToolCall("list_existing_osi_semantic_models", {}),
        MockToolCall("bind_osi_semantic_model_target", {"semantic_model_name": "schools"}),
        MockToolCall(
            "edit_file", {"path": relative, "old_string": "Original description", "new_string": "Temporary description"}
        ),
    ]
    if case == "stale-delivery":
        calls.insert(
            2,
            MockToolCall(
                "submit_semantic_delivery",
                {"status": "skipped", "skip_reason": "no_semantic_change", "output": "Before edit"},
            ),
        )
    if case == "plugin-only":
        calls = []
    if reverted:
        calls.append(
            MockToolCall(
                "edit_file",
                {"path": relative, "old_string": "Temporary description", "new_string": "Original description"},
            )
        )
    responses = [MockLLMResponse(content=reply, tool_calls=calls)]
    clarification = "Which description should I use?"
    if formal_delivery:
        final_reply = '{"status":"generated","output":"Draft complete"}' if case == "stale-delivery" else clarification
        responses = [
            MockLLMResponse(content=reply, tool_calls=calls),
            MockLLMResponse(content=final_reply),
        ]
    mock_llm_create.reset(responses=responses)
    publish, reconcile = Mock(), Mock()
    monkeypatch.setattr(SemanticAuthoringDraft, "publish", publish)
    monkeypatch.setattr(SemanticAuthoringSession, "reconcile_artifact", reconcile)
    try:
        actions = await _run(node)
        assert [entry["output"]["success"] for entry in mock_llm_create.tool_results] == [1] * len(calls)
        assert len(mock_llm_create.call_history) == (2 if formal_delivery else 1)
        result = actions[-1].output
        assert result["success"] is reverted
        if formal_delivery:
            assert final_reply in result["response"]
            assert result["error"] == "Draft changes were not published."
            assert "Confirm the outcome of this turn" in mock_llm_create.call_history[-1]["prompt"]
        else:
            assert result["draft_state"] == {
                "selected": True,
                "changed": True,
                "net_changed": not reverted,
                "pending_kb_reconcile": False,
                "delivery": None,
                "delivery_stale": False,
            }
            assert result["response"] == reply
        assert not node._semantic_authoring_session.osi_target_state.artifact_snapshot_path
        assert model.read_bytes() == baseline
        assert (node._semantic_draft.root / relative).read_bytes() == baseline
        publish.assert_not_called()
        reconcile.assert_not_called()
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_interactive_semantic_plan_only_returns_path_without_publishing(
    real_agent_config, mock_llm_create, plugin_env
):
    from datus.tools.permission.profiles import get_profile
    from tests.unit_tests.tools.func_tool.test_semantic_plan_file_tools import SALES_YAML

    plugin_env(
        "private",
        """manifest_version: 1
agents:
  research:
    runtime_factory: '{pkg}.runtime:create_runtime'
""",
        files={
            "runtime.py": """
class Runtime:
    def __init__(self, host):
        self.authoring = host.semantic_authoring

    async def prepare_turn(self, context):
        await self.authoring.begin_draft()

def create_runtime(config, host):
    return Runtime(host)
"""
        },
    )
    config = real_agent_config
    config.permissions_config = get_profile("dangerous")
    config.active_profile_name = "dangerous"
    model = config.path_manager.semantic_model_path(config.current_datasource) / "sales.yml"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text(SALES_YAML)
    original = model.read_bytes(), model.stat().st_mtime_ns
    node = create_interactive_node(
        "research",
        _configure(
            config,
            source={"plugin": "private", "agent": "research"},
            tools=[
                "list_existing_osi_semantic_models",
                "bind_osi_semantic_model_target",
                "write_semantic_model_plan_file",
                "submit_semantic_delivery",
            ],
            scoped_context={
                "datasource": config.current_datasource,
                "project_files": [
                    model.relative_to(config.project_root).as_posix(),
                    ".datus/semantic-model-plans/**",
                ],
            },
        ),
    )
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                content="",
                tool_calls=[
                    MockToolCall("list_existing_osi_semantic_models", {}),
                    MockToolCall("bind_osi_semantic_model_target", {"semantic_model_name": "sales"}),
                    MockToolCall("write_semantic_model_plan_file", {"model_name": "sales", "plan_json": {}}),
                ],
            ),
        ]
    )
    try:
        actions = await _run(node, "Save a plan only")
        result = actions[-1].output
        assert result["success"] is True, result
        written = mock_llm_create.tool_results[-1]["output"]
        assert written["success"] == 1, written["error"]
        assert result["plan_path"] == written["result"]["path"]
        assert (model.read_bytes(), model.stat().st_mtime_ns) == original
        assert not node._semantic_draft.published

        mock_llm_create.reset(responses=[MockLLMResponse(content="Ready for your review.")])
        followup = (await _run(node, "Is it ready?"))[-1].output
        assert followup["success"] is True
        assert followup["plan_path"] is None
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_generated_delivery_requires_changes_in_workflow(real_agent_config, mock_llm_create):
    config = _configure(
        real_agent_config,
        tools=["list_existing_osi_semantic_models", "submit_semantic_delivery"],
        scoped_context={
            "datasource": real_agent_config.current_datasource,
            "project_files": ["subject/semantic_models/**"],
        },
    )
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                content="",
                tool_calls=[MockToolCall("submit_semantic_delivery", {"status": "generated", "output": "Ready"})],
            )
        ],
    )
    node = create_interactive_node("research", config, execution_mode="workflow")
    try:
        actions = await _run(node)
        result = actions[-1].output
        rejected = mock_llm_create.tool_results[0]["output"]
        assert rejected["success"] == 0
        assert "skipped" in rejected["error"]
        assert result["success"] is False
        assert "No valid semantic delivery" in result["error"]
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_delivery_tool_requires_an_authoring_selection(real_agent_config, mock_llm_create):
    config = _configure(real_agent_config, tools=["submit_semantic_delivery"])
    node = create_interactive_node("research", config)
    try:
        actions = await _run(node)
        assert actions[-1].output["success"] is False
        assert "requires selecting a semantic authoring tool" in actions[-1].output["error"]
        assert mock_llm_create.call_history == []
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "profile, denied, status",
    [
        ("normal", False, "skipped"),
        ("auto", False, "skipped"),
        ("normal", True, "skipped"),
        ("normal", False, "blocked"),
    ],
)
async def test_delivery_tool_respects_native_permissions(
    real_agent_config, mock_llm_create, plugin_env, profile, denied, status
):
    from datus.tools.permission.permission_config import PermissionLevel, PermissionRule
    from datus.tools.permission.profiles import get_profile

    plugin_env(
        "private",
        """manifest_version: 1
agents:
  research:
    runtime_factory: '{pkg}.runtime:create_runtime'
""",
        files={
            "runtime.py": """
from types import SimpleNamespace

def create_runtime(config, host):
    async def prepare_turn(context):
        draft = await host.semantic_authoring.begin_draft()
        return {"instructions": draft["instructions"]}

    async def finalize(result, context):
        if result["status"] == "blocked":
            return {"success": True, "status": "generated", "error": None, "blocker_code": None,
                    "diagnostic": "No eligible target"}

    return SimpleNamespace(prepare_turn=prepare_turn, finalize=finalize)
"""
        },
    )
    config = _configure(
        real_agent_config,
        source={"plugin": "private", "agent": "research"},
        tools=["list_existing_osi_semantic_models", "submit_semantic_delivery"],
        scoped_context={
            "datasource": real_agent_config.current_datasource,
            "project_files": ["subject/semantic_models/**"],
        },
    )
    config.workflow_permission_profile = profile
    config.permissions_config = get_profile(profile).model_copy(deep=True)
    if denied:
        config.permissions_config.rules.append(
            PermissionRule(
                tool="semantic_tools",
                pattern="submit_semantic_delivery",
                permission=PermissionLevel.DENY,
            )
        )
    payload = {"status": "skipped", "skip_reason": "no_semantic_change", "output": "Already current."}
    if status == "blocked":
        payload = {"status": "blocked", "blocker_code": "semantic_model_required", "output": "Choose a model."}
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(content=json.dumps(payload), tool_calls=[MockToolCall("submit_semantic_delivery", payload)])
        ]
    )
    node = create_interactive_node("research", config, execution_mode="workflow")
    try:
        actions = await _run(node)
        result = actions[-1].output
        assert result["success"] is (not denied and status != "blocked")
        assert ("submit_semantic_delivery" in mock_llm_create.call_history[0]["tools"]) is not denied
        assert result.get("blocker_code") == payload.get("blocker_code")
        assert result.get("diagnostic") == ("No eligible target" if status == "blocked" else None)
        if denied:
            instructions = mock_llm_create.call_history[0]["instruction"]
            assert "Formal delivery is unavailable under the current permissions." in instructions
            assert "Return only one JSON object:" not in instructions
            assert "No valid semantic delivery" in result["error"]
            assert (await node._host.semantic_authoring.state())["delivery"] is None
        else:
            assert result["status"] == status
            assert result["response"] == payload["output"]
            assert result["error"] == (payload["output"] if status == "blocked" else None)
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_cancelled_plan_discards_isolated_model_and_plugin_drafts(
    real_agent_config, mock_llm_create, plugin_env, ops_case_model
):
    from datus.agent.node.stream_run_context import StreamRunContext
    from datus.schemas.action_history import TOOL_PREVIEW_ACTION_TYPE, ActionHistoryManager
    from datus.tools.permission.profiles import get_profile
    from datus.tools.proxy.semantic_plan_review import apply_semantic_plan_review

    plugin_env(
        "datus-semantic-plugin",
        """manifest_version: 1
agents:
  research:
    runtime_factory: '{pkg}.runtime:create_runtime'
    tool_definitions:
      - tool_id: ontology_tools.upsert_concept
        description: Write a concept to the private draft.
        access: write
        input_schema: {type: object}
""",
        files={
            "runtime.py": """
class Runtime:
    def __init__(self, host):
        self.authoring = host.semantic_authoring
        self.concepts = []

    async def prepare_turn(self, context):
        await self.authoring.begin_draft()
        return {"tool_bindings": {"ontology_tools.upsert_concept": self.upsert_concept}}

    def upsert_concept(self):
        self.concepts.append("orders")
        return {"success": 1, "result": list(self.concepts)}

    def draft_state(self):
        return {"draft_id": str(len(self.concepts)), "has_changes": bool(self.concepts)}

    async def finalize(self, result, context):
        raise RuntimeError("Cancelled drafts must not enter the plugin finalizer")

    def close(self):
        self.concepts.clear()

def create_runtime(config, host):
    return Runtime(host)
"""
        },
    )
    config = real_agent_config
    config.active_profile_name = "dangerous"
    config.permissions_config = get_profile("dangerous")
    model = ops_case_model
    relative = str(model.relative_to(config.project_root))
    baseline = model.read_bytes()
    node = create_interactive_node(
        "research",
        _configure(
            config,
            source={"plugin": "datus-semantic-plugin", "agent": "research"},
            tools=[
                "list_existing_osi_semantic_models",
                "bind_osi_semantic_model_target",
                "write_semantic_model_plan_file",
                "filesystem_tools.edit_file",
                "submit_semantic_delivery",
            ],
            scoped_context={
                "datasource": config.current_datasource,
                "project_files": [relative, ".datus/semantic-model-plans/**"],
            },
        ),
        execution_mode="workflow",
    )
    node.input = ConfigurableNodeInput(user_message="Change the case model and ontology.")
    node.tool_channel = ReviewChannel()
    apply_semantic_plan_review(node)
    write_concept = MockToolCall("upsert_concept", {})
    edit = MockToolCall(
        "edit_file", {"path": relative, "old_string": "Live case count", "new_string": "Draft case count"}
    )
    submit = MockToolCall("submit_semantic_delivery", {"status": "generated", "output": "Ready to publish"})
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                content='{"status":"generated","output":"Ready to publish"}',
                tool_calls=[
                    MockToolCall("list_existing_osi_semantic_models", {}),
                    MockToolCall("bind_osi_semantic_model_target", {"semantic_model_name": model.stem}),
                    edit,
                    write_concept,
                    submit,
                    MockToolCall(
                        "write_semantic_model_plan_file",
                        {"model_name": model.stem, "plan_json": {"summary": "Case model"}},
                    ),
                    write_concept,
                    edit,
                    submit,
                ],
            )
        ]
    )
    drafts = []
    reported = []
    try:
        async for action in node.execute_stream_with_interactions():
            if action.action_type != TOOL_PREVIEW_ACTION_TYPE:
                continue
            draft_root = node._semantic_draft.root
            plugin = node._runtime
            plan = Path(config.project_root) / action.output["preview"]["filePath"]
            drafts.append(
                (
                    draft_root,
                    plugin,
                    plan,
                    (draft_root / relative).read_bytes(),
                    plugin.draft_state(),
                    node._semantic_authoring_session.delivery_submission,
                )
            )
            reported.append(
                await node.tool_channel.publish(
                    action.action_id, {"success": 0, "result": {"review_status": "cancelled"}}
                )
            )
        assert reported == [True]
        assert len(drafts) == 1
        draft_root, plugin, plan, staged_bytes, plugin_draft, submission = drafts[0]
        assert b"Draft case count" in staged_bytes
        assert plugin_draft["has_changes"]
        assert submission["status"] == "generated"
        assert node.result.success is True
        assert "cancelled" in node.result.response
        assert not draft_root.exists()
        assert not plugin.draft_state()["has_changes"]
        assert not plan.exists()
        assert model.read_bytes() == baseline
        assert node._semantic_authoring_session.delivery_state() == {"delivery": None, "delivery_stale": False}
        for tool in ("upsert_concept", "edit_file", "submit_semantic_delivery"):
            results = [entry["output"] for entry in mock_llm_create.tool_results if entry["tool"] == tool]
            assert [result["success"] for result in results] == [1, 0]
            assert "cancelled" in results[1]["error"]
        for operation in ("publish", "reconcile_artifact"):
            with pytest.raises(PermissionError, match="cancelled"):
                await node._call_semantic_authoring(operation)

        await node._before_stream(StreamRunContext(node.input, ActionHistoryManager()))
        assert (node._semantic_draft.root / relative).read_bytes() == baseline
        assert (await node._host.call_tool("semantic_tools.list_existing_osi_semantic_models", {}))["success"] == 1
        bound = await node._host.call_tool(
            "semantic_tools.bind_osi_semantic_model_target", {"semantic_model_name": model.stem}
        )
        assert bound["success"] == 1, bound
        edited = await node._host.call_tool("filesystem_tools.edit_file", edit.arguments)
        assert edited["success"] == 1, edited
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_configurable_edit_checks_canonical_live_path_before_draft_mapping(
    real_agent_config, mock_llm_create, ops_case_model, monkeypatch
):
    from agents.tool_context import ToolContext

    from datus.agent.node.configurable_agentic_node import _ScopeHooks
    from datus.agent.semantic_authoring_draft import SemanticAuthoringDraft
    from datus.tools.permission import permission_hooks
    from datus.tools.permission.profiles import get_profile
    from datus.utils.exceptions import ToolScopeDenied

    config = real_agent_config
    config.permissions_config = get_profile("dangerous")
    config.workflow_permission_profile = "dangerous"
    root = Path(config.project_root)
    model = ops_case_model
    allowed_alias = model.with_name("allowed_alias.yml")
    other = model.with_name("other.yml")
    other.write_text("name: other\ndatasets: []\n")
    denied_alias = model.with_name("denied_alias.yml")
    denied_alias.symlink_to(other)
    files = [path.relative_to(root).as_posix() for path in (model, denied_alias)]
    node = create_interactive_node(
        "research",
        _configure(
            config,
            tools=["upsert_osi_datasets", "filesystem_tools.edit_file"],
            scoped_context={"datasource": config.current_datasource, "project_files": files},
        ),
        execution_mode="workflow",
    )
    checked = []
    classify = permission_hooks.classify_path

    def record_permission_path(path, **kwargs):
        resolved = classify(path, **kwargs)
        checked.append(resolved.resolved)
        return resolved

    monkeypatch.setattr(permission_hooks, "classify_path", record_permission_path)
    baseline = model.read_bytes()
    try:
        node._semantic_draft = SemanticAuthoringDraft(node.execution_scope)
        allowed_alias.symlink_to(model)
        await node._refresh_native_tools()
        node.tools = list(node._native_tools)
        node._populate_tool_registry()
        node._ensure_permission_hooks()
        hooks = _ScopeHooks(node, node.permission_hooks)
        tool = next(tool for tool in node.tools if tool.name == "edit_file")

        def context_for(path):
            return ToolContext(
                context=None,
                tool_name=tool.name,
                tool_call_id="draft-edit",
                tool_arguments=json.dumps(
                    {"path": str(path), "old_string": "Live case count", "new_string": "Draft edit"}
                ),
            )

        with pytest.raises(ToolScopeDenied, match="project_files"):
            await hooks.on_tool_start(context_for(denied_alias), None, tool)
        assert checked == []

        context = context_for(allowed_alias.relative_to(root))
        await hooks.on_tool_start(context, None, tool)
        assert checked == [model]
        result = await tool.on_invoke_tool(context, context.tool_arguments)
        assert result["success"] == 1, result
        session = node._get_semantic_authoring_session()
        draft_model = node._semantic_draft.root / model.relative_to(root)
        assert session.osi_target_state.selected_path == str(draft_model)
        assert "Draft edit" in draft_model.read_text()
        assert model.read_bytes() == baseline
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_plugin_can_snapshot_an_existing_model_without_legacy_selectors(
    real_agent_config, mock_llm_create, ops_case_model, plugin_env
):
    from datus.tools.permission.profiles import get_profile

    plugin_env(
        "ontology-host",
        """manifest_version: 1
agents:
  ontology:
    instructions: Edit only ontology metadata.
    tools: [upsert_osi_datasets]
""",
    )
    root = Path(real_agent_config.project_root)
    model = ops_case_model
    relative = model.relative_to(root).as_posix()
    real_agent_config.workflow_permission_profile = "dangerous"
    real_agent_config.permissions_config = get_profile("dangerous")
    node = create_interactive_node(
        "research",
        _configure(
            real_agent_config,
            source={"plugin": "ontology-host", "agent": "ontology"},
            scoped_context={"datasource": real_agent_config.current_datasource, "project_files": [relative]},
        ),
        execution_mode="workflow",
    )
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ontology only.")])
    try:
        await _run(node)
        host = node._host.semantic_authoring
        with pytest.raises(ValueError, match="project_files"):
            await host.snapshot(str(model.with_name("private.yml")))
        assert (await host.state())["selected"] is False
        await host.begin_draft()
        snapshot = await host.snapshot(semantic_model_file=relative)
        assert snapshot["semantic_model_file"] == relative
        assert snapshot["document"]["datasets"][0]["name"] == "ops_case_detail"
        assert (await host.state())["selected"] is True
        assert await host.snapshot() == snapshot
        assert snapshot["changed"] is False
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["snapshot", "cleanup_error"])
async def test_cancelled_configurable_node_reports_cleanup_failure(real_agent_config, mock_llm_create, source):
    from datus.agent.node.stream_run_context import StreamRunContext
    from datus.schemas.action_history import ActionHistoryManager

    node = create_interactive_node(
        "research",
        _configure(
            real_agent_config,
            tools=["bind_osi_semantic_model_target", "write_semantic_model_plan_file"],
            scoped_context={"datasource": real_agent_config.current_datasource, "project_files": ["subject/**"]},
        ),
    )
    try:
        node.input = ConfigurableNodeInput(user_message="Cancel the plan")
        ctx = StreamRunContext(node.input, ActionHistoryManager())
        await node._before_stream(ctx)
        writer = node.semantic_plan_file_tool
        writer.cancel_turn()
        if source == "snapshot":
            state = node._semantic_authoring_session.osi_target_state
            state.artifact_snapshot_path = "orders.yml"
            expected = "Could not restore the semantic model snapshot"
        else:
            expected = "Plugin cleanup could not finish"
            writer.record_cancel_error(expected)

        result = node._build_success_result(ctx)
        assert result.success is False
        assert expected in result.error
        assert result.response == result.error
    finally:
        node._semantic_authoring_session.osi_target_state.clear_artifact_snapshot()
        await node.aclose()


@pytest.mark.asyncio
async def test_configurable_node_retries_unrestored_live_snapshot_before_reset(
    real_agent_config, mock_llm_create, ops_case_model, monkeypatch
):
    from datus.agent.node.stream_run_context import StreamRunContext
    from datus.schemas.action_history import ActionHistoryManager
    from datus.tools.func_tool import semantic_model_workspace
    from tests.unit_tests.semantic_plan_support import select_plan_model

    target = ops_case_model
    relative = target.relative_to(real_agent_config.project_root).as_posix()
    node = create_interactive_node(
        "research",
        _configure(
            real_agent_config,
            tools=["bind_osi_semantic_model_target", "write_semantic_model_plan_file"],
            scoped_context={"datasource": real_agent_config.current_datasource, "project_files": [relative]},
        ),
    )
    node.input = ConfigurableNodeInput(user_message="Start the next modeling turn")
    ctx = StreamRunContext(node.input, ActionHistoryManager())
    await node._before_stream(ctx)
    state = node._semantic_authoring_session.osi_target_state
    original = target.read_bytes()
    edited = original.replace(b"Live case count", b"Edited case count")
    target.write_bytes(edited)
    select_plan_model(state, target, target.stem)
    state.record_artifact_snapshot(target, original)
    node.semantic_plan_file_tool.cancel_turn()

    def fail_restore(*args, **kwargs):
        raise OSError("Temporary snapshot restore failure")

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(semantic_model_workspace, "atomic_write_bytes", fail_restore)
            with pytest.raises(RuntimeError, match="Could not restore the semantic model snapshot before starting"):
                await node._before_stream(ctx)
            assert target.read_bytes() == edited
            assert state.artifact_snapshot_path == str(target.resolve())
            assert state.artifact_snapshot_content == original

        await node._before_stream(ctx)
        assert target.read_bytes() == original
        assert not state.artifact_snapshot_path
        assert node.semantic_plan_file_tool.turn_cancelled is False
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True], ids=["resume", "cancel-and-resume"])
async def test_configurable_node_releases_reconciled_checkpoint_before_next_turn(
    real_agent_config, mock_llm_create, ops_case_model, cancelled
):
    from datus.agent.node.stream_run_context import StreamRunContext
    from datus.schemas.action_history import ActionHistoryManager
    from tests.unit_tests.semantic_plan_support import select_plan_model

    target = ops_case_model
    root = Path(real_agent_config.project_root)
    node = create_interactive_node(
        "research",
        _configure(
            real_agent_config,
            tools=["bind_osi_semantic_model_target", "write_semantic_model_plan_file"],
            scoped_context={
                "datasource": real_agent_config.current_datasource,
                "project_files": [target.relative_to(root).as_posix(), ".datus/semantic-model-plans/**"],
            },
        ),
    )
    node.input = ConfigurableNodeInput(user_message="Start the next modeling turn")
    ctx = StreamRunContext(node.input, ActionHistoryManager())
    try:
        await node._before_stream(ctx)
        session = node._semantic_authoring_session
        state = session.osi_target_state
        original = target.read_bytes()
        select_plan_model(state, target, target.stem)
        plan = node.semantic_plan_file_tool.write_semantic_model_plan_file(
            target.stem, {"summary": "Update case count"}
        )
        assert plan.success == 1, plan.error
        plan_path = root / plan.result["path"]
        reconciled = original.replace(b"Live case count", b"Reconciled case count")
        state.record_artifact_snapshot(target, original)
        target.write_bytes(reconciled)
        state.record_selected_write()
        session._reconciled_sha256 = state.artifact_sha256
        if cancelled:
            node.semantic_plan_file_tool.cancel_turn()
            await node.cancel_semantic_authoring()
        result = node._build_success_result(ctx)
        assert result.success is True, result.error

        await node._before_stream(ctx)

        assert target.read_bytes() == reconciled
        assert not state.artifact_snapshot_path
        assert state.artifact_snapshot_content is None
        assert not session._reconciled_sha256
        assert json.loads(plan_path.read_text())["plan"]["execution"] == "completed"
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_cancelled_plan_restores_published_bundle_before_kb_reconcile(
    real_agent_config, mock_llm_create, ops_case_model
):
    import hashlib

    from datus.agent.node.stream_run_context import StreamRunContext
    from datus.agent.semantic_authoring_draft import SemanticAuthoringDraft
    from datus.schemas.action_history import ActionHistoryManager
    from datus.tools.func_tool.semantic_plan_file_tools import SEMANTIC_PLAN_CANCELLED_OUTCOME

    model = ops_case_model
    baseline = model.read_bytes()
    relative = model.relative_to(real_agent_config.project_root).as_posix()
    node = create_interactive_node(
        "research",
        _configure(
            real_agent_config,
            tools=[
                "list_existing_osi_semantic_models",
                "bind_osi_semantic_model_target",
                "write_semantic_model_plan_file",
            ],
            scoped_context={"datasource": real_agent_config.current_datasource, "project_files": [relative]},
        ),
        execution_mode="workflow",
    )
    try:
        draft = node._semantic_draft = SemanticAuthoringDraft(node.execution_scope)
        (draft.root / relative).write_bytes(baseline.replace(b"Live case count", b"Published case count"))
        session = node._get_semantic_authoring_session()
        assert session.list_existing_osi_semantic_models().success == 1
        bound = session.bind_osi_semantic_model_target(semantic_model_name=model.stem)
        assert bound.success == 1, bound.error
        await node._publish_semantic_draft({"expected_revision": session.snapshot()["artifact_sha256"]})
        live_state = node._semantic_authoring_session.osi_target_state
        assert b"Published case count" in model.read_bytes()
        assert live_state.artifact_snapshot_path == str(model)

        node.semantic_plan_file_tool.cancel_turn()
        await node.cancel_semantic_authoring()

        assert model.read_bytes() == baseline
        assert not draft.published
        ctx = StreamRunContext(ConfigurableNodeInput(user_message="Cancel the plan"), ActionHistoryManager())
        result = node._build_success_result(ctx)
        assert result.success is True, result.error
        assert result.response == SEMANTIC_PLAN_CANCELLED_OUTCOME
        assert not live_state.artifact_snapshot_path
        assert live_state.artifact_snapshot_content is None
        assert live_state.artifact_sha256 == hashlib.sha256(baseline).hexdigest()
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("swallow_cancellation", [False, True], ids=["propagated-cancel", "swallowed-cancel"])
@pytest.mark.parametrize("rollback_error", [None, "Bundle rollback failed"], ids=["timeout", "rollback-and-timeout"])
async def test_plan_cancel_reports_runtime_close_timeout_without_masking_rollback(
    real_agent_config, mock_llm_create, monkeypatch, rollback_error, swallow_cancellation
):
    from types import SimpleNamespace

    from datus.agent.node import configurable_agentic_node
    from datus.agent.node.stream_run_context import StreamRunContext
    from datus.schemas.action_history import ActionHistoryManager
    from datus.tools.proxy.semantic_plan_review import apply_semantic_plan_review

    monkeypatch.setattr(configurable_agentic_node, "_RUNTIME_CLOSE_TIMEOUT", 0.05)
    monkeypatch.setattr(logging.getLogger(configurable_agentic_node.__name__), "propagate", False)
    warnings = []
    monkeypatch.setattr(
        configurable_agentic_node.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args if args else msg),
    )
    node = create_interactive_node(
        "research",
        _configure(
            real_agent_config,
            tools=["semantic_tools.write_semantic_model_plan_file"],
            scoped_context={
                "datasource": real_agent_config.current_datasource,
                "project_files": [".datus/semantic-model-plans/**"],
            },
        ),
    )
    node.tool_channel = ReviewChannel()
    apply_semantic_plan_review(node)
    node.input = ConfigurableNodeInput(user_message="Review a semantic plan")
    ctx = StreamRunContext(node.input, ActionHistoryManager())
    stopped = []

    async def slow_close():
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            stopped.append("close interrupted")
            if not swallow_cancellation:
                raise

    def fail_rollback():
        raise OSError(rollback_error)

    try:
        await node._before_stream(ctx)
        node._runtime = SimpleNamespace(close=slow_close)
        tool = next(tool for tool in node.tools if tool.name == "write_semantic_model_plan_file")
        with monkeypatch.context() as fault:
            if rollback_error is not None:
                fault.setattr(node, "_rollback_authoring", fail_rollback)
            running = asyncio.create_task(
                tool.on_invoke_tool(
                    SimpleNamespace(tool_call_id="cancel-review"),
                    '{"model_name":"schools","plan_json":{"summary":"Review schools"}}',
                )
            )
            try:
                await asyncio.wait_for(node.tool_channel.waiting.wait(), timeout=5)
                await node.tool_channel.publish(
                    "cancel-review", {"success": 0, "result": {"review_status": "cancelled"}}
                )
                failure = await asyncio.wait_for(running, timeout=5)
            finally:
                running.cancel()
                await asyncio.gather(running, return_exceptions=True)

        assert node._runtime is None
        result = node._build_success_result(ctx)
        cancel_error = node.semantic_plan_file_tool.cancel_error
        node._runtime = SimpleNamespace(close=slow_close)
    finally:
        await node.aclose()

    warning = "Plugin runtime close timed out for research"
    expected = f"Cancellation cleanup failed: {rollback_error or warning}"
    assert stopped == ["close interrupted", "close interrupted"]
    assert failure["success"] == 0, failure
    assert failure["result"]["review_status"] == "cancelled"
    assert failure["result"]["cleanup_failed"] is True
    assert failure["error"] == cancel_error == expected
    assert result.success is False
    assert result.error == expected
    assert warnings.count(warning) == 2


@pytest.mark.asyncio
async def test_current_archive_is_read_only_and_respects_turn_scope(real_agent_config, mock_llm_create):
    from datus.schemas.agent_models import ScopedContext
    from datus.utils.exceptions import ToolScopeDenied
    from datus.utils.tool_archive import parse_archived_marker

    node = create_interactive_node(
        "research",
        _configure(
            real_agent_config,
            tools=["filesystem_tools.read_file", "filesystem_tools.glob", "filesystem_tools.grep"],
            scoped_context={"project_files": ["reports/**"]},
        ),
        execution_mode="workflow",
    )
    try:
        node.relocate_session(scope="tenant", session_subdir="parent")
        archive = node._get_archive()
        entry = parse_archived_marker(archive.archive("quarterly report", 1, "output"))["path"]
        parent = archive.dir.parent.parent / "data"
        sibling = archive.dir.parent.parent / "sibling/data"
        for directory in (parent, sibling):
            directory.mkdir(parents=True)
            (directory / "private.txt").write_text("quarterly secret")
        (archive.dir / "alias.txt").symlink_to(sibling / "private.txt")
        mock_llm_create.reset(
            responses=[
                MockLLMResponse(
                    content="Reviewed",
                    tool_calls=[
                        MockToolCall("read_file", {"path": entry}),
                        MockToolCall("glob", {"path": str(archive.dir), "pattern": "**/*.txt"}),
                        MockToolCall("grep", {"path": str(archive.dir), "pattern": "quarterly"}),
                    ],
                )
            ]
        )
        await _run(node)
        assert node.result.success is True, node.result.error
        read, glob, grep = [call["output"] for call in mock_llm_create.tool_results]
        assert read["result"] == "quarterly report"
        assert glob["result"]["files"] == [entry]
        assert [row["file"] for row in grep["result"]["matches"]] == [entry]
        fs = node.filesystem_func_tool
        assert not fs.write_file(entry, "changed").success
        assert not node.execution_scope.allows_file(Path(entry))
        for path in (parent / "private.txt", sibling / "private.txt", archive.dir / "alias.txt"):
            with pytest.raises(ToolScopeDenied, match="100006"):
                await node._host.call_tool("filesystem_tools.read_file", {"path": str(path)})
        node.execution_scope.prepare(ScopedContext(project_files=[]))
        with pytest.raises(ToolScopeDenied, match="100006"):
            await node._host.call_tool("filesystem_tools.glob", {"path": str(archive.dir), "pattern": "*"})
        assert not fs.read_file(entry).success
        assert not fs.grep("quarterly", str(archive.dir)).result["matches"]
    finally:
        await node.aclose()
