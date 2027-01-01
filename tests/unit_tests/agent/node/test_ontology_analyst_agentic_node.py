# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from datus.agent.node.stream_run_context import StreamRunContext
from datus.configuration.node_type import NodeType
from datus.schemas.base import BaseInput
from datus.tools.func_tool.base import FuncToolResult
from datus.tools.registry.dosi_catalog import DOSI_ONTOLOGY_GROUPS
from datus.utils.exceptions import DatusException

CATALOG = {
    "ontology": "Aviation",
    "concepts": [
        {"name": "Airport", "identity": ["code"], "root": True},
        {"name": "Flight", "identity": ["id"], "root": True},
        {"name": "FlightAlert", "identity": ["id"], "root": True},
    ],
}


def _fake_function_tool(method):
    tool = Mock()
    tool.name = getattr(method, "__name__", None) or getattr(method, "_mock_name", "tool")
    return tool


def _runtime(*, has_ontology=True, unpaired=(), catalog=None, datasource="flights_db"):
    runtime = Mock()
    runtime.datasource = datasource
    runtime.has_ontology.return_value = has_ontology
    runtime.unpaired_ontologies.return_value = list(unpaired)
    runtime.describe = AsyncMock(return_value=CATALOG if catalog is None else catalog)
    return runtime


def _semantic_tools(runtime):
    tools = Mock()
    tools.runtime = runtime
    tools._runtime_unavailable_message.return_value = "Dosi runtime unavailable: bad yaml"
    names = (
        "list_metrics",
        "get_metric",
        "query_metrics",
        "attribute_metrics",
        "attribute_dimensions",
        "describe_concept",
        "find_concept_paths",
        "select_records",
    )
    tools.selected_tools.return_value = [
        SimpleNamespace(name=name, description=name, params_json_schema={}) for name in names
    ]
    return tools


def _context_tools():
    tools = Mock()
    tools._metric_subject_tree.return_value = FuncToolResult(result={})
    tools.search_metrics = Mock(name="search_metrics")
    return tools


def _make_node(
    real_agent_config,
    *,
    runtime=None,
    supports=True,
    node_config=None,
    node_name="ontology_analyst",
    semantic_tools_error=None,
):
    from datus.agent.node.ontology_analyst_agentic_node import OntologyAnalystAgenticNode

    if node_config is not None:
        real_agent_config.agentic_nodes[node_name] = node_config
    runtime = _runtime() if runtime is None else runtime
    semantic_tools = _semantic_tools(runtime)
    semantic_tools_factory = Mock(return_value=semantic_tools, side_effect=semantic_tools_error)
    with (
        patch("datus.agent.node.ask_metrics_agentic_node.SemanticTools", semantic_tools_factory),
        patch("datus.agent.node.ask_metrics_agentic_node.ContextSearchTools", return_value=_context_tools()),
        patch("datus.agent.node.ask_metrics_agentic_node.trans_to_function_tool", side_effect=_fake_function_tool),
        patch("datus.agent.node.ontology_analyst_agentic_node.binding_supports_ontology", return_value=supports),
    ):
        node = OntologyAnalystAgenticNode(
            node_id="ontology_analyst_test",
            description="Ontology analyst",
            node_type=NodeType.TYPE_ONTOLOGY_ANALYST,
            agent_config=real_agent_config,
            node_name=node_name,
        )
    return node, semantic_tools_factory, runtime


class TestSetup:
    def test_default_tools_read_the_ontology_and_its_detail_rows(self, real_agent_config, mock_llm_create):
        node, factory, _ = _make_node(real_agent_config)

        assert node.startup_error is None
        assert [tool.name for tool in node.tools] == [
            "list_metrics",
            "get_metric",
            "query_metrics",
            "attribute_metrics",
            "attribute_dimensions",
            "describe_concept",
            "find_concept_paths",
            "select_records",
            "search_metrics",
            "read_file",
        ]
        assert factory.call_args.kwargs["tool_groups"] == DOSI_ONTOLOGY_GROUPS
        assert factory.call_args.kwargs["metrics_only"] is False

    def test_catalog_is_loaded_into_the_prompt(self, real_agent_config, mock_llm_create):
        node, _, runtime = _make_node(real_agent_config)

        runtime.describe.assert_awaited_once_with()
        assert node.concept_catalog_mode == "full"
        assert node.concept_catalog_count == 3
        prompt = node._get_system_prompt()
        assert "## Concept Catalog" in prompt
        assert '"FlightAlert"' in prompt
        assert re.findall(r'<required_skill name="([^"]+)">', prompt) == ["dosi-query", "dosi-ontology"]

    def test_large_catalog_prompts_names_only(self, real_agent_config, mock_llm_create):
        catalog = {"concepts": [{"name": f"C{i}", "identity": ["id"], "root": True} for i in range(5)]}
        node, _, _ = _make_node(
            real_agent_config,
            runtime=_runtime(catalog=catalog),
            node_config={"concept_catalog_prompt_limit": 3},
        )
        assert node.concept_catalog_mode == "partial"
        excerpt = json.loads(node.concept_catalog_prompt)
        assert excerpt == {"concept_names": ["C0", "C1", "C2", "C3", "C4"], "total_concepts": 5}
        assert "only their names are listed" in node._get_system_prompt()

    @pytest.mark.parametrize("raw_limit", [0, -1, "many", True])
    def test_invalid_catalog_limit_uses_default(self, real_agent_config, mock_llm_create, raw_limit):
        node, _, _ = _make_node(real_agent_config, node_config={"concept_catalog_prompt_limit": raw_limit})
        assert node.concept_catalog_mode == "full"

    def test_multi_ontology_catalog_counts_every_concept(self, real_agent_config, mock_llm_create):
        catalog = {"ontologies": [CATALOG, {"concepts": [{"name": "Store"}]}]}
        node, _, _ = _make_node(real_agent_config, runtime=_runtime(catalog=catalog))
        assert node.concept_catalog_count == 4


class TestStartupErrors:
    """ontology_analyst never degrades: each missing prerequisite becomes a startup error."""

    @staticmethod
    def _missing(node, *fragments):
        """Fragments absent from the startup error; an empty error misses all of them."""
        error = node.startup_error or ""
        return [fragment for fragment in fragments if fragment not in error]

    def test_binding_without_ontology_support(self, real_agent_config, mock_llm_create):
        node, _, runtime = _make_node(real_agent_config, supports=False)
        assert self._missing(node, "binding cannot describe ontologies") == []
        runtime.describe.assert_not_called()

    def test_runtime_unavailable(self, real_agent_config, mock_llm_create):
        runtime = Mock()
        from datus.agent.node.ontology_analyst_agentic_node import OntologyAnalystAgenticNode

        with (
            patch("datus.agent.node.ask_metrics_agentic_node.SemanticTools") as factory,
            patch("datus.agent.node.ask_metrics_agentic_node.ContextSearchTools", return_value=_context_tools()),
            patch("datus.agent.node.ask_metrics_agentic_node.trans_to_function_tool", side_effect=_fake_function_tool),
            patch("datus.agent.node.ontology_analyst_agentic_node.binding_supports_ontology", return_value=True),
        ):
            tools = _semantic_tools(runtime)
            tools.runtime = None
            factory.return_value = tools
            node = OntologyAnalystAgenticNode(
                node_id="n",
                description="d",
                node_type=NodeType.TYPE_ONTOLOGY_ANALYST,
                agent_config=real_agent_config,
            )
        assert self._missing(node, "bad yaml") == []

    def test_no_ontology_points_to_ask_metrics(self, real_agent_config, mock_llm_create):
        node, _, runtime = _make_node(real_agent_config, runtime=_runtime(has_ontology=False))
        expected_dir = str(real_agent_config.path_manager.ontology_dir)
        assert (
            self._missing(
                node,
                "no ontology for datasource 'flights_db'",
                expected_dir,
                "subject/semantic_models/flights_db/",
                "ask_metrics",
            )
            == []
        )
        runtime.describe.assert_not_called()

    def test_unpaired_ontology_names_the_file(self, real_agent_config, mock_llm_create):
        runtime = _runtime(has_ontology=False, unpaired=["/p/subject/ontology/hr-hr.mapping.yaml"])
        node, _, _ = _make_node(real_agent_config, runtime=runtime)
        assert (
            self._missing(
                node,
                "no ontology for datasource 'flights_db'",
                "hr-hr.mapping.yaml",
                "could not be bound",
                "../semantic_models/<datasource>/<model>.yaml",
                "ask_metrics",
            )
            == []
        )
        # The directory is project-wide: an unbound file is never pinned on this datasource.
        assert "of datasource 'flights_db'" not in node.startup_error

    def test_ontology_load_failure(self, real_agent_config, mock_llm_create):
        runtime = _runtime()
        runtime.has_ontology.side_effect = RuntimeError("[ontology_ref_unresolved] semantic_model_ref has no iri")
        node, _, _ = _make_node(real_agent_config, runtime=runtime)
        assert self._missing(node, "ontology_ref_unresolved") == []

    def test_describe_failure(self, real_agent_config, mock_llm_create):
        runtime = _runtime()
        runtime.describe = AsyncMock(side_effect=RuntimeError("engine exploded"))
        node, _, _ = _make_node(real_agent_config, runtime=runtime)
        assert self._missing(node, "failed to describe the ontology", "engine exploded") == []

    def test_semantic_tools_failure_keeps_the_parent_error(self, real_agent_config, mock_llm_create):
        node, _, _ = _make_node(real_agent_config, semantic_tools_error=RuntimeError("no dosi"))
        assert self._missing(node, "Dosi runtime unavailable: no dosi") == []

    @pytest.mark.asyncio
    async def test_startup_error_raises_on_first_turn_with_node_name(self, real_agent_config, mock_llm_create):
        node, _, _ = _make_node(real_agent_config, runtime=_runtime(has_ontology=False))
        with pytest.raises(DatusException, match="ontology_analyst is unavailable: no ontology"):
            await node._before_stream(Mock())


class TestPromptAndResult:
    def test_custom_prompt_falls_back_to_ontology_template(self, real_agent_config, mock_llm_create):
        node, _, _ = _make_node(real_agent_config, node_config={"type": "ontology_analyst"}, node_name="flight_ops")
        prompt_manager = Mock()
        prompt_manager.render_template.side_effect = [FileNotFoundError("missing"), "builtin ontology prompt"]
        with patch("datus.prompts.prompt_manager.get_prompt_manager", return_value=prompt_manager):
            prompt = node._get_system_prompt()
        assert "builtin ontology prompt" in prompt
        calls = prompt_manager.render_template.call_args_list
        assert calls[0].kwargs["template_name"] == "flight_ops_system"
        assert calls[1].kwargs["template_name"] == "ontology_analyst_system"

    def test_missing_builtin_template_is_not_masked(self, real_agent_config, mock_llm_create):
        node, _, _ = _make_node(real_agent_config)
        prompt_manager = Mock()
        prompt_manager.render_template.side_effect = FileNotFoundError("missing")
        with patch("datus.prompts.prompt_manager.get_prompt_manager", return_value=prompt_manager):
            with pytest.raises(FileNotFoundError):
                node._get_system_prompt()
        assert prompt_manager.render_template.call_count == 1

    def test_success_result_uses_ontology_result_class(self, real_agent_config, mock_llm_create):
        from datus.schemas.action_history import ActionHistoryManager
        from datus.schemas.ontology_analyst_agentic_node_models import OntologyAnalystNodeResult

        node, _, _ = _make_node(real_agent_config)
        ctx = StreamRunContext(
            user_input=BaseInput(), action_history_manager=ActionHistoryManager(), response_content="answer"
        )
        result = node._build_success_result(ctx)
        assert isinstance(result, OntologyAnalystNodeResult)
        assert result.response == "answer"


@pytest.fixture
def skilled_reader(real_agent_config, mock_llm_create, tmp_path):
    """An agent with two skills, one of which holds a link out of its folder, in a project with a private file."""
    from datus.agent.node.node_factory import create_interactive_node
    from datus.tools.skill_tools.skill_config import SkillConfig

    skills = tmp_path / "skills"
    for name in ("guidance", "other"):
        (skills / name / "references").mkdir(parents=True)
        (skills / name / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Guide\n---\nRead more.md.\n")
        (skills / name / "references/more.md").write_text(f"more of {name}")
    private = Path(real_agent_config.project_root) / "private.csv"
    private.write_text("salary")
    (skills / "guidance/references/link.md").symlink_to(private)
    real_agent_config.skills_config = SkillConfig(directories=[str(skills)])

    def build(**tools):
        config = {"node_class": "ontology_analyst", "skills": "guidance,other", **tools}
        real_agent_config.agentic_nodes["reader"] = config
        node = create_interactive_node("reader", real_agent_config, execution_mode="workflow")
        reader = next(tool for tool in node.tools if tool.name == "read_file")

        def read(path):
            return asyncio.run(reader.on_invoke_tool(None, json.dumps({"path": str(path)})))

        return node, read

    return build, skills, private


@pytest.mark.parametrize("tools", [{}, {"tools": "semantic_tools.*,filesystem_tools.read_file"}])
def test_read_file_opens_the_files_of_loaded_skills_only(skilled_reader, tools):
    build, skills, private = skilled_reader
    node, read = build(**tools)
    guide = skills / "guidance/references/more.md"
    assert "loaded skill" in read(guide)["error"]
    assert node.skill_func_tool.load_skill("guidance").success == 1
    assert read(guide)["result"] == "more of guidance"
    for path in (private.name, private, skills / "guidance/references/link.md", skills / "other/references/more.md"):
        answer = read(path)
        assert "loaded skill" in answer["error"] and answer["result"] is None, path


def test_a_configuration_that_grants_the_file_tools_grants_the_project(skilled_reader):
    build, _, private = skilled_reader
    _, read = build(tools="semantic_tools.*,filesystem_tools.*")
    assert read(private.name)["result"] == "salary"


@pytest.mark.asyncio
async def test_same_session_recovers_when_ontology_appears(real_agent_config, mock_llm_create):
    import shutil

    from datus.agent.node.node_factory import create_interactive_node

    data = Path(__file__).parents[3] / "data"
    source = real_agent_config.current_datasource
    paths = real_agent_config.path_manager
    model_dir = paths.semantic_model_path(source)
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(data / "semantic_models/aviation/aviation.yaml", model_dir)
    node = create_interactive_node("ontology_analyst", real_agent_config, execution_mode="workflow")
    with pytest.raises(DatusException, match="no ontology"):
        await node._before_stream(Mock())

    shutil.copytree(data / "ontology", paths.ontology_dir, dirs_exist_ok=True)
    for path in paths.ontology_dir.glob("*.mapping.yaml"):
        path.write_text(path.read_text().replace("semantic_models/aviation/", f"semantic_models/{source}/"))
    await node._before_stream(Mock())
    node._refresh_turn_tools(None)
    assert "FlightAlert" in node.concept_catalog_prompt
    assert "describe_concept" in {tool.name for tool in node.tools}
    for path in paths.ontology_dir.glob("*.mapping.yaml"):
        path.unlink()
    with pytest.raises(DatusException, match="no ontology"):
        await node._before_stream(Mock())
    assert node.concept_catalog == {}
