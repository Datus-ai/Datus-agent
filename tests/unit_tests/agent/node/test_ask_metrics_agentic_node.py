# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

from datus.agent.node.stream_run_context import StreamRunContext
from datus.configuration.node_type import NodeType
from datus.schemas.base import BaseInput
from datus.tools.func_tool.base import FuncToolResult
from datus.tools.registry.dosi_catalog import DOSI_METRIC_GROUPS, dosi_tool_ids, dosi_tools


@pytest.mark.parametrize("mode", ["interactive", "workflow"])
@pytest.mark.parametrize("is_subagent", [False, True])
def test_real_query_node_keeps_the_interaction_channel_on_rebuild(
    real_agent_config, mock_llm_create, mode, is_subagent
):
    """Real query-node assembly mounts session channels independently of resource selections."""
    from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode

    node = AskMetricsAgenticNode(
        node_id="interaction_reader",
        description="Reader interaction regression",
        node_type="ask_metrics",
        node_name="ask_metrics",
        agent_config=real_agent_config,
        execution_mode=mode,
        is_subagent=is_subagent,
    )
    for _ in range(2):
        captured_tools = node.tools
        node._prepare_turn_tools()
        node._compose_hooks()
        assert captured_tools is node.tools
        assert sum(tool.name == "ask_user" for tool in captured_tools) == int(mode == "interactive")
        node.setup_tools()


@pytest.mark.parametrize("mode", ["interactive", "workflow"])
def test_custom_delegation_preserves_parent_execution_and_profile(real_agent_config, mock_llm_create, mode):
    """The real custom-node factory preserves interactive channels and the parent's profile."""
    from types import SimpleNamespace

    from datus.tools.func_tool.sub_agent_task_tool import SubAgentTaskTool
    from datus.tools.permission.permission_manager import PermissionManager

    real_agent_config.agentic_nodes["custom_reader"] = {"node_class": "ask_metrics", "tools": "semantic_tools.*"}
    tool = SubAgentTaskTool(agent_config=real_agent_config)
    tool._parent_node = SimpleNamespace(
        execution_mode=mode, permission_manager=PermissionManager(active_profile="auto")
    )
    node = tool._create_node("custom_reader")
    assert node.execution_mode == mode
    assert node.permission_manager.active_profile == ("auto" if mode == "interactive" else "dangerous")
    node._prepare_turn_tools()
    node._compose_hooks()
    assert sum(t.name == "ask_user" for t in node.tools) == int(mode == "interactive")


@pytest.mark.asyncio
async def test_late_custom_question_reaches_the_already_listening_parent(real_agent_config, mock_llm_create):
    """Mounting a child question channel must retain the parent's active collector queue."""
    import asyncio
    from types import SimpleNamespace

    from datus.cli.execution_state import InteractionBroker
    from datus.tools.func_tool.sub_agent_task_tool import SubAgentTaskTool
    from datus.tools.permission.permission_manager import PermissionManager

    real_agent_config.agentic_nodes["custom_reader"] = {"node_class": "ask_metrics", "tools": "semantic_tools.*"}
    task = SubAgentTaskTool(agent_config=real_agent_config)
    task._parent_node = SimpleNamespace(
        execution_mode="interactive", permission_manager=PermissionManager(active_profile="auto")
    )
    node = task._create_node("custom_reader")
    broker = InteractionBroker()
    task._inject_broker(node, broker)
    stream = broker.fetch()
    received = asyncio.create_task(anext(stream))
    question = None
    await asyncio.sleep(0)
    try:
        node._prepare_turn_tools()
        node._compose_hooks()
        question = asyncio.create_task(
            node.ask_user_tool.ask_user([{"question": "Continue reading?", "options": ["Proceed", "Cancel"]}])
        )
        action = await asyncio.wait_for(received, timeout=1)
        assert await broker.submit(action.action_id, [["1"]])
        result = await asyncio.wait_for(question, timeout=1)
        assert result.success == 1
        assert json.loads(result.result)[0]["answer"] == "Proceed"
    finally:
        broker.close()
        await asyncio.sleep(0)
        pending = [received, *([question] if question is not None else [])]
        for future in pending:
            future.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await stream.aclose()


def _fake_function_tool(method, **kwargs):
    tool = Mock()
    tool.name = getattr(method, "__name__", None) or getattr(method, "_mock_name", "tool")
    tool.excluded_params = kwargs.get("excluded_params")
    return tool


#: What the engine offers for a project of at most one model.
METRIC_TOOLS = [
    tool.split(".")[1]
    for tool in dosi_tool_ids(DOSI_METRIC_GROUPS, metrics_only=True)
    if tool != "semantic_tools.list_models"
]


def _write_model(agent_config):
    folder = agent_config.path_manager.semantic_model_path(agent_config.current_datasource)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "schools.yml").write_text("""
version: 0.3.0.dev0
name: schools
datasets:
- name: schools
  source: schools
  fields:
  - {name: county, expression: {sql: County}}
  - {name: code, expression: {sql: CDSCode}}
metrics:
- {name: school_count, expression: {sql: COUNT(schools.code)}}
""")


def _context_tools(tree, semantic_objects=True):
    tools = Mock()
    tools._metric_subject_tree.return_value = FuncToolResult(result=tree)
    for name in ("search_metrics", "search_semantic_objects"):
        setattr(tools, name, Mock(name=name))
    tools.has_semantic_objects = semantic_objects
    return tools


def _make_node(real_agent_config, *, tree, node_config=None, node_name="ask_metrics", input_data=None):
    from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode

    if node_config is not None:
        real_agent_config.agentic_nodes[node_name] = node_config

    context_tools = _context_tools(tree)
    with (
        patch("datus.agent.node.ask_metrics_agentic_node.ContextSearchTools", return_value=context_tools),
        patch("datus.agent.node.ask_metrics_agentic_node.trans_to_function_tool", side_effect=_fake_function_tool),
    ):
        node = AskMetricsAgenticNode(
            node_id="ask_metrics_test",
            description="Ask metrics",
            node_type=NodeType.TYPE_ASK_METRICS,
            input_data=input_data,
            agent_config=real_agent_config,
            node_name=node_name,
        )
    return node, node.semantic_tools, context_tools


class TestAskMetricsAgenticNode:
    @pytest.mark.parametrize(
        ("tools", "expected"),
        [
            ("semantic_tools.*", METRIC_TOOLS),
            ("semantic_tools.query_metrics", ["query_metrics"]),
            ("semantic_tools.*, semantic_tools.select_records", [*METRIC_TOOLS, "select_records"]),
        ],
    )
    def test_the_engines_tools_answer_from_the_projects_models(
        self, real_agent_config, mock_llm_create, tools, expected
    ):
        """Detail records are read only where the configuration names the tool."""
        _write_model(real_agent_config)
        node, _, _ = _make_node(real_agent_config, tree={}, node_config={"tools": tools})
        mounted = {tool.name: tool for tool in node.tools}
        assert sorted(mounted) == sorted(expected)

        answer = asyncio.run(mounted["query_metrics"].on_invoke_tool(None, json.dumps({"metrics": ["school_count"]})))
        assert answer["success"] == 1 and answer["result"].splitlines()[-1] == "17686"

    def test_a_model_added_between_turns_shows_in_the_tools(self, real_agent_config, mock_llm_create):
        _write_model(real_agent_config)
        node, _, _ = _make_node(real_agent_config, tree={}, node_config={"tools": "semantic_tools.*"})
        assert "list_models" not in {tool.name for tool in node.tools}
        before = list(node.tools)
        node._refresh_turn_tools(None)
        assert node.tools == before

        folder = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
        second = (folder / "schools.yml").read_text().replace("schools\ndatasets", "other\ndatasets")
        (folder / "other.yml").write_text(second.replace("school_count", "other_count"))
        node._refresh_turn_tools(None)
        assert "list_models" in {tool.name for tool in node.tools}

    def test_a_workflow_gets_no_rows_from_the_answer(self, real_agent_config, mock_llm_create, monkeypatch):
        """No query of the agent stands for its answer: a later node that needs rows is told so."""
        from datus.agent.node import ask_metrics_agentic_node as module
        from datus.agent.node.output_node import OutputNode
        from datus.agent.workflow import Workflow
        from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeResult
        from datus.schemas.node_models import SQLContext, SqlTask
        from datus.utils.exceptions import DatusException

        warnings = []
        monkeypatch.setattr(module.logger, "warning", lambda message, *args: warnings.append(message % args))
        node, _, _ = _make_node(real_agent_config, tree={}, node_config={"require_final_result_selection": True})
        assert [text for text in warnings if "require_final_result_selection is no longer read" in text]

        query = {"action_type": "query_metrics", "status": "success", "output": {"result": "rows: 1\n\nrevenue\n7"}}
        node.result = AskMetricsNodeResult(success=True, response="7", action_history=[query])
        task = SqlTask(id="1", task="What was the revenue?", database_name="db")
        workflow = Workflow("answer", task, agent_config=real_agent_config)
        output = OutputNode("output", "Output", "output", agent_config=real_agent_config)
        for earlier in ([], [SQLContext(sql_query="SELECT 999", sql_return="n\n999", row_count=1)]):
            workflow.context.sql_contexts = earlier
            assert node.update_context(workflow)["success"]
            assert workflow.context.sql_contexts == earlier
            with pytest.raises(DatusException, match="answers in text, such as ask_metrics, leaves no SQL and no rows"):
                output.setup_input(workflow)
        workflow.context.sql_contexts.append(SQLContext(sql_query="SELECT 5", sql_return="n\n5", row_count=1))
        output.setup_input(workflow)
        assert (output.input.gen_sql, output.input.sql_result) == ("SELECT 5", "n\n5")

    def test_prompt_names_no_parameter_of_the_engines_tools(self, real_agent_config, mock_llm_create):
        node, _, _ = _make_node(real_agent_config, tree={"Sales": {"Orders": {"metrics": ["revenue"]}}})
        prompt = node._get_system_prompt()
        parameters = {name for tool in dosi_tools().values() for name in tool.input_schema["properties"] if "_" in name}
        retired = {"time_start", "time_granularity", "context_filter", "dry_run", "result_id", "page_size"}
        assert parameters
        assert [name for name in sorted(parameters | retired) if name in prompt] == []

    def test_small_subject_tree_in_prompt_and_no_list_subject_tree_tool(self, real_agent_config, mock_llm_create):
        tree = {
            "Sales": {
                "Orders": {
                    "metrics": ["order_count", "revenue"],
                    "reference_sql": ["orders_revenue.sql"],
                    "knowledge": ["orders business rules"],
                    "reference_template": ["orders_template"],
                }
            }
        }

        node, _, _ = _make_node(real_agent_config, tree=tree)

        tool_names = [tool.name for tool in node.tools]
        assert tool_names == [
            "search_metrics",
            *METRIC_TOOLS,
            "read_file",
            "glob",
            "grep",
        ]
        assert node.subject_tree_mode == "full"
        assert node.subject_tree_metric_entries == [
            {"path": ["Sales", "Orders"], "metrics": ["order_count", "revenue"]}
        ]

        prompt = node._get_system_prompt()
        assert "The complete metric subject entries are available below" in prompt
        assert "order_count" in prompt
        subject_tree_prompt = node.subject_tree_prompt
        assert "order_count" in subject_tree_prompt
        assert "orders_revenue.sql" not in prompt
        assert "orders business rules" not in prompt
        assert "orders_template" not in prompt
        assert "reference_sql" not in subject_tree_prompt
        assert "knowledge" not in subject_tree_prompt
        assert "reference_template" not in subject_tree_prompt
        # list_subject_tree is mounted only for a partial tree.
        assert "list_subject_tree" not in prompt
        assert "do not call `search_metrics` for metrics that match these entries directly" in prompt
        assert "When the subject tree gives a direct metric/path match" in prompt
        assert "dedicated catalog metric" in prompt
        assert "## Explaining a Change" in prompt
        assert "call `attribute_metrics` first, then `attribute_dimensions` on the nodes" in prompt
        assert "Compare candidate dimensions in parallel calls" in prompt
        assert "look inside the groups with the largest effects, of either sign" in prompt
        assert "When the status is not complete, say so and give the reason" in prompt
        # How to read a result is the tools' own description, not the prompt's.
        for absent in ("drill_down", "per_dimension", "strategy", "non_additive", "dimension_analysis_failed"):
            assert absent not in prompt, absent
        assert "Do not invent helper metrics" in prompt
        assert "do not add a filter that enumerates dimension values" in prompt
        assert "request those metrics in one `query_metrics` call" in prompt
        assert "query all requested catalog metrics together" in prompt
        assert "do not add sibling display/name/label dimensions" in prompt
        assert "Call `get_dataset` for every dataset the query reads" in prompt
        assert node.subject_tree_prompt_limit == 100

    def test_prompt_names_only_mounted_tools(self, real_agent_config, mock_llm_create):
        node, _, _ = _make_node(
            real_agent_config,
            tree={"Sales": {"Orders": {"metrics": ["revenue"]}}},
            node_config={
                "tools": "semantic_tools.list_metrics, semantic_tools.get_metric, semantic_tools.query_metrics"
            },
        )
        assert {tool.name for tool in node.tools} == {"list_metrics", "get_metric", "query_metrics"}

        prompt = node._get_system_prompt()

        for absent in (
            "attribution",
            "Attribution",
            "search_metrics",
            "search_semantic_objects",
            "list_subject_tree",
            "get_dataset",
        ):
            assert absent not in prompt, absent
        # The steps stay numbered in order when a tool's step is left out.
        assert "3. Call `get_metric` for each metric before querying it.\n" in prompt
        assert "4. Call `query_metrics` to retrieve metric values." in prompt
        assert "`query_metrics` is the only tool that may produce metric results." in prompt
        assert "Use them as the routing catalog for direct metric matching." in prompt

    def test_reference_date_is_injected_into_runtime_context(self, real_agent_config, mock_llm_create):
        from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeInput

        node, _, _ = _make_node(
            real_agent_config,
            tree={"Sales": {"Orders": {"metrics": ["order_count"]}}},
            input_data=AskMetricsNodeInput(
                user_message="How many activities started in June?",
                reference_date="2025-12-31",
            ),
        )

        prompt = node._get_system_prompt()

        assert "Current context:" in prompt
        assert "Current date: 2025-12-31" in prompt
        assert "Available datasources:" not in prompt
        assert "Current sql files root directory:" not in prompt

    def test_large_subject_tree_exposes_list_subject_tree_tool(self, real_agent_config, mock_llm_create):
        tree = {
            "Domain": {
                f"Subject_{idx}": {
                    "metrics": [f"metric_{idx}"],
                    "reference_sql": [f"reference_{idx}.sql"],
                }
                for idx in range(101)
            }
        }

        node, _, _ = _make_node(real_agent_config, tree=tree)

        tool_names = [tool.name for tool in node.tools]
        assert "list_subject_tree" in tool_names
        assert node.subject_tree_mode == "partial"
        assert len(node.subject_tree_metric_entries) == 101

        prompt = node._get_system_prompt()
        assert "The metric subject tree has 101 entries" in prompt
        assert "use the excerpt for direct metric matching" in prompt
        assert "total_entries" in prompt
        assert "reference_0.sql" not in prompt

        result = node.list_subject_tree()
        assert result.success == 1
        assert result.result["total_entries"] == 101
        assert result.result["entries"][0] == {"path": ["Domain", "Subject_0"], "metrics": ["metric_0"]}
        assert "reference_sql" not in result.result["entries"][0]

    def test_subject_tree_entries_without_metrics_are_not_prompted(self, real_agent_config, mock_llm_create):
        tree = {
            "Sales": {
                "OnlyKnowledge": {"reference_sql": ["sales.sql"], "knowledge": ["sales rules"]},
                "Orders": {"metrics": ["order_count"]},
            }
        }

        node, _, _ = _make_node(real_agent_config, tree=tree)

        assert node.subject_tree_mode == "full"
        assert node.subject_tree_metric_entries == [{"path": ["Sales", "Orders"], "metrics": ["order_count"]}]

        prompt = node._get_system_prompt()
        assert "order_count" in prompt
        assert "OnlyKnowledge" not in prompt
        assert "sales.sql" not in prompt
        assert "sales rules" not in prompt

    def test_subject_tree_prompt_limit_is_configurable(self, real_agent_config, mock_llm_create):
        tree = {"Domain": {f"Subject_{idx}": {"metrics": [f"metric_{idx}"]} for idx in range(3)}}

        node, _, _ = _make_node(
            real_agent_config,
            tree=tree,
            node_config={"subject_tree_prompt_limit": 2},
        )

        tool_names = [tool.name for tool in node.tools]
        assert node.subject_tree_prompt_limit == 2
        assert node.subject_tree_mode == "partial"
        assert "list_subject_tree" in tool_names

        prompt = node._get_system_prompt()
        assert "The first 2 entries are shown below" in prompt
        assert "metric_0" in prompt
        assert "metric_1" in prompt
        assert "metric_2" not in prompt

    def test_invalid_subject_tree_prompt_limit_uses_default(self, real_agent_config, mock_llm_create):
        tree = {"Sales": {"Orders": {"metrics": ["revenue"]}}}

        text_node, _, _ = _make_node(
            real_agent_config,
            tree=tree,
            node_config={"subject_tree_prompt_limit": "invalid"},
            node_name="custom_metric_agent",
        )
        bool_node, _, _ = _make_node(
            real_agent_config,
            tree=tree,
            node_config={"subject_tree_prompt_limit": True},
            node_name="another_metric_agent",
        )

        assert text_node.subject_tree_prompt_limit == text_node.SUBJECT_TREE_PROMPT_LIMIT
        assert bool_node.subject_tree_prompt_limit == bool_node.SUBJECT_TREE_PROMPT_LIMIT

    def test_mcp_servers_attached_from_node_config(self, real_agent_config, mock_llm_create):
        """A custom agent's ``mcp`` selection is attached by the AgenticNode base."""
        tree = {"Sales": {"Orders": {"metrics": ["revenue"]}}}
        mock_server = MagicMock()

        with patch(
            "datus.agent.node.agentic_node.AgenticNode._setup_mcp_server_from_config",
            return_value=mock_server,
        ) as mock_setup:
            node, _, _ = _make_node(
                real_agent_config,
                tree=tree,
                node_config={"type": "ask_metrics", "mcp": "test_server"},
                node_name="mcp_metric_agent",
            )

        mock_setup.assert_called_once_with("test_server")
        assert node.mcp_servers == {"test_server": mock_server}

    def test_tools_follow_custom_configuration(self, real_agent_config, mock_llm_create):
        tree = {"Sales": {"Orders": {"metrics": ["revenue"]}}}

        node, _, _ = _make_node(
            real_agent_config,
            tree=tree,
            node_config={
                "type": "ask_metrics",
                "tools": "context_search_tools.search_metrics, semantic_tools.query_metrics",
            },
            node_name="custom_metric_agent",
        )

        assert [tool.name for tool in node.tools] == ["search_metrics", "query_metrics"]

    def test_tools_config_accepts_list_and_invalid_config_falls_back(self, real_agent_config, mock_llm_create):
        tree = {"Sales": {"Orders": {"metrics": ["revenue"]}}}

        list_node, _, _ = _make_node(
            real_agent_config,
            tree=tree,
            node_config={"tools": ["semantic_tools.query_metrics", "context_search_tools.search_metrics"]},
            node_name="custom_metric_agent",
        )
        invalid_node, _, _ = _make_node(
            real_agent_config,
            tree=tree,
            node_config={"tools": {"semantic_tools": ["query_metrics"]}},
            node_name="another_metric_agent",
        )

        assert [tool.name for tool in list_node.tools] == ["query_metrics", "search_metrics"]
        assert [tool.name for tool in invalid_node.tools] == [
            "search_metrics",
            *METRIC_TOOLS,
            "read_file",
            "glob",
            "grep",
        ]

    def test_unsupported_tool_patterns_are_ignored(self, real_agent_config, mock_llm_create):
        node, _, _ = _make_node(
            real_agent_config,
            tree={"Sales": {"Orders": {"metrics": ["revenue"]}}},
            node_config={"tools": "unknown_tools.*"},
            node_name="custom_metric_agent",
        )

        node._setup_tool_pattern("semantic_tools.missing_method")

        assert node.tools == []

    def test_custom_configuration_can_add_tools_outside_default_surface(
        self,
        real_agent_config,
        mock_llm_create,
    ):
        tree = {"Sales": {"Orders": {"metrics": ["revenue"]}}}
        db_tools = Mock()
        db_tools.read_query = Mock(name="read_query")
        db_tools.to_function_tool.side_effect = _fake_function_tool
        # Plain-string category + name list so the registry scanner picks the
        # mock up (Mock auto-attributes are excluded by the isinstance(str)
        # guard in ``AgenticNode._iter_tool_groups``).
        db_tools.permission_category = "db_tools"
        db_tools.all_tools_name = lambda: ["read_query"]
        # Model available_tools() explicitly instead of relying on Mock
        # auto-creation, so the double mirrors the full production contract
        # (permission_category + available_tools() + all_tools_name()).
        db_tools.available_tools.return_value = [_fake_function_tool(db_tools.read_query)]
        date_parsing_tools = Mock()
        date_parsing_tools.parse_temporal_expressions = Mock(name="parse_temporal_expressions")
        date_parsing_tools.permission_category = "date_parsing_tools"
        date_parsing_tools.all_tools_name = lambda: ["parse_temporal_expressions"]
        date_parsing_tools.available_tools.return_value = [
            _fake_function_tool(date_parsing_tools.parse_temporal_expressions)
        ]

        with (
            patch("datus.agent.node.ask_metrics_agentic_node.DBFuncTool", return_value=db_tools),
            patch("datus.agent.node.ask_metrics_agentic_node.DateParsingTools", return_value=date_parsing_tools),
        ):
            node, _, _ = _make_node(
                real_agent_config,
                tree=tree,
                node_config={
                    "type": "ask_metrics",
                    "tools": "db_tools.read_query, date_parsing_tools.parse_temporal_expressions",
                },
                node_name="custom_metric_agent",
            )

        assert [tool.name for tool in node.tools] == ["read_query", "parse_temporal_expressions"]
        node._populate_tool_registry()
        registry = node.tool_registry.to_dict()
        assert registry.get("read_query") == "db_tools"
        assert registry.get("parse_temporal_expressions") == "date_parsing_tools"

    def test_db_tools_use_input_database(self, real_agent_config, mock_llm_create):
        from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeInput

        node, _, _ = _make_node(
            real_agent_config,
            tree={"Sales": {"Orders": {"metrics": ["revenue"]}}},
            node_config={"type": "ask_metrics", "tools": "db_tools.read_query"},
            input_data=AskMetricsNodeInput(user_message="Show revenue", database="california_schools"),
        )

        assert node.db_func_tool._default_database == "california_schools"

    def test_setup_tools_refreshes_db_tools_for_changed_input_database(self, real_agent_config, mock_llm_create):
        from datus.schemas.ask_metrics_agentic_node_models import AskMetricsNodeInput

        tree = {"Sales": {"Orders": {"metrics": ["revenue"]}}}
        node, _, _ = _make_node(
            real_agent_config,
            tree=tree,
            node_config={"type": "ask_metrics", "tools": "db_tools.read_query"},
        )
        original_db_tool = node.db_func_tool

        node.input = AskMetricsNodeInput(user_message="Show revenue", database="california_schools")
        with (
            patch("datus.agent.node.ask_metrics_agentic_node.ContextSearchTools", return_value=_context_tools(tree)),
            patch("datus.agent.node.ask_metrics_agentic_node.trans_to_function_tool", side_effect=_fake_function_tool),
        ):
            node.setup_tools()

        assert node.db_func_tool is not original_db_tool
        assert node.db_func_tool._default_database == "california_schools"

    def test_setup_tools_handles_context_search_failure(self, real_agent_config, mock_llm_create):
        from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode

        with (
            patch("datus.agent.node.ask_metrics_agentic_node.ContextSearchTools", side_effect=RuntimeError("rag down")),
            patch("datus.agent.node.ask_metrics_agentic_node.trans_to_function_tool", side_effect=_fake_function_tool),
        ):
            node = AskMetricsAgenticNode(
                node_id="ask_metrics_test",
                description="Ask metrics",
                node_type=NodeType.TYPE_ASK_METRICS,
                agent_config=real_agent_config,
                node_name="ask_metrics",
            )

        assert node.context_search_tools is None
        assert node.subject_tree_mode == "none"
        tree = node.list_subject_tree(datasource=real_agent_config.current_datasource)
        assert not tree.success and "unavailable" in tree.error
        assert [tool.name for tool in node.tools] == [
            *METRIC_TOOLS,
            "read_file",
            "glob",
            "grep",
        ]

    def test_setup_tools_handles_semantic_setup_failure(self, real_agent_config, mock_llm_create):
        from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode

        context_tools = _context_tools({"Sales": {"Orders": {"metrics": ["revenue"]}}})
        with (
            patch("datus.agent.node.ask_metrics_agentic_node.ContextSearchTools", return_value=context_tools),
            patch("datus.agent.node.ask_metrics_agentic_node.SemanticTools", side_effect=RuntimeError("bad runtime")),
            patch("datus.agent.node.ask_metrics_agentic_node.trans_to_function_tool", side_effect=_fake_function_tool),
        ):
            node = AskMetricsAgenticNode(
                node_id="ask_metrics_test",
                description="Ask metrics",
                node_type=NodeType.TYPE_ASK_METRICS,
                agent_config=real_agent_config,
                node_name="ask_metrics",
            )

        assert node.startup_error == "Dosi runtime unavailable: bad runtime"
        assert node.tools == []

    def test_configured_list_subject_tree_only_exposed_for_partial_tree(self, real_agent_config, mock_llm_create):
        small_tree = {"Sales": {"Orders": {"metrics": ["revenue"]}}}
        small_node, _, _ = _make_node(
            real_agent_config,
            tree=small_tree,
            node_config={"type": "ask_metrics", "tools": "context_search_tools.list_subject_tree"},
            node_name="custom_metric_agent",
        )
        assert "list_subject_tree" not in [tool.name for tool in small_node.tools]

        large_tree = {"Domain": {f"Subject_{idx}": {"metrics": [f"metric_{idx}"]} for idx in range(3)}}
        large_node, _, _ = _make_node(
            real_agent_config,
            tree=large_tree,
            node_config={
                "type": "ask_metrics",
                "tools": "context_search_tools.list_subject_tree",
                "subject_tree_prompt_limit": 2,
            },
            node_name="custom_metric_agent",
        )
        assert [tool.name for tool in large_node.tools] == ["list_subject_tree"]

    def test_custom_prompt_template_and_version_are_used(self, real_agent_config, mock_llm_create):
        node, _, _ = _make_node(
            real_agent_config,
            tree={"Sales": {"Orders": {"metrics": ["revenue"]}}},
            node_config={"type": "ask_metrics", "prompt_version": "2.0"},
            node_name="custom_metric_agent",
        )

        prompt_manager = Mock()
        prompt_manager.render_template.return_value = "custom ask metrics prompt"
        with patch("datus.prompts.prompt_manager.get_prompt_manager", return_value=prompt_manager):
            prompt = node._get_system_prompt()

        assert "custom ask metrics prompt" in prompt
        prompt_manager.render_template.assert_called_once()
        call_kwargs = prompt_manager.render_template.call_args.kwargs
        assert call_kwargs["template_name"] == "custom_metric_agent_system"
        assert call_kwargs["version"] == "2.0"

    def test_custom_prompt_falls_back_to_builtin_template(self, real_agent_config, mock_llm_create):
        node, _, _ = _make_node(
            real_agent_config,
            tree={"Sales": {"Orders": {"metrics": ["revenue"]}}},
            node_config={"type": "ask_metrics", "prompt_version": "2.0"},
            node_name="custom_metric_agent",
        )

        prompt_manager = Mock()
        prompt_manager.render_template.side_effect = [FileNotFoundError("missing"), "builtin ask metrics prompt"]
        with patch("datus.prompts.prompt_manager.get_prompt_manager", return_value=prompt_manager):
            prompt = node._get_system_prompt()

        assert "builtin ask metrics prompt" in prompt
        assert prompt_manager.render_template.call_args_list[0].kwargs["template_name"] == "custom_metric_agent_system"
        assert prompt_manager.render_template.call_args_list[1].kwargs["template_name"] == "ask_metrics_system"
        assert prompt_manager.render_template.call_args_list[1].kwargs["version"] == "2.0"

    def test_success_result_reports_sorted_tools_used(self, real_agent_config, mock_llm_create):
        from datus.schemas.action_history import ActionHistory, ActionHistoryManager, ActionRole, ActionStatus

        node, _, _ = _make_node(real_agent_config, tree={})
        action_history_manager = ActionHistoryManager()
        for action_type in ("query_metrics", "get_metric", "query_metrics"):
            action_history_manager.add_action(
                ActionHistory.create_action(
                    role=ActionRole.TOOL,
                    action_type=action_type,
                    messages="",
                    input_data={},
                    output_data={},
                    status=ActionStatus.SUCCESS,
                )
            )

        result = node._build_success_result(
            StreamRunContext(
                user_input=BaseInput(),
                response_content="done",
                last_successful_output=None,
                action_history_manager=action_history_manager,
            )
        )

        assert result.execution_stats["tools_used"] == ["get_metric", "query_metrics"]

    def test_success_result_uses_last_output_fallback_and_stringifies(self, real_agent_config, mock_llm_create):
        from datus.schemas.action_history import ActionHistoryManager

        node, _, _ = _make_node(real_agent_config, tree={})

        result = node._build_success_result(
            StreamRunContext(
                user_input=BaseInput(),
                response_content="",
                last_successful_output={"response": {"value": 10}},
                action_history_manager=ActionHistoryManager(),
            )
        )

        assert result.response == "{'value': 10}"
        assert result.markdown_report == "{'value': 10}"

    def test_mounted_tool_surface_is_narrow(self, real_agent_config, mock_llm_create):
        """The mounted tool surface stays the DEFAULT_TOOLS whitelist.

        The registry intentionally registers each class's full name surface
        (superset, name -> category lookup only); narrowness is enforced by
        ``node.tools``, so assert on the mounted names instead.
        """
        tree = {"Sales": {"metrics": ["revenue"]}}
        node, _, _ = _make_node(real_agent_config, tree=tree)

        assert {tool.name for tool in node.tools} == {
            *METRIC_TOOLS,
            "search_metrics",
            "read_file",
            "glob",
            "grep",
        }

    @pytest.mark.asyncio
    async def test_default_file_tools_read_project_knowledge_without_write_tools(
        self, real_agent_config, mock_llm_create
    ):
        from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode

        knowledge_dir = Path(real_agent_config.project_root) / "knowledge"
        knowledge_dir.mkdir()
        source = knowledge_dir / "business.md"
        source.write_text("Business context: the campaign targets managed accounts.\n", encoding="utf-8")
        node = AskMetricsAgenticNode(
            node_id="ask_metrics_business_files",
            description="Read project business context",
            node_type=NodeType.TYPE_ASK_METRICS,
            agent_config=real_agent_config,
            node_name="ask_metrics",
        )
        tools = {tool.name: tool for tool in node.tools}

        assert {
            "read_file",
            "glob",
            "grep",
            "query_metrics",
            "attribute_metrics",
            "attribute_dimensions",
        } <= tools.keys()
        assert not {"write_file", "edit_file", "delete_file", "bash", "execute_sql"} & tools.keys()
        for name, args, expected in (
            ("glob", {"pattern": "*.md", "path": "knowledge"}, "business.md"),
            ("grep", {"pattern": "managed accounts", "path": "knowledge"}, "business.md"),
            ("read_file", {"path": "knowledge/business.md"}, "the campaign targets managed accounts"),
        ):
            result = await tools[name].on_invoke_tool(None, json.dumps(args))
            assert result["success"] == 1, result
            assert expected in str(result["result"])
            assert node.tool_registry.get(name) == "filesystem_tools"
        assert source.read_text(encoding="utf-8") == "Business context: the campaign targets managed accounts.\n"

    @pytest.mark.parametrize("file_tool", [None, "read_file", "glob", "grep"])
    def test_explicit_tool_config_controls_file_access_and_prompt(self, real_agent_config, mock_llm_create, file_tool):
        patterns = [
            "semantic_tools.list_metrics",
            "semantic_tools.get_metric",
            "semantic_tools.query_metrics",
            "semantic_tools.attribute_metrics",
            "semantic_tools.attribute_dimensions",
        ]
        if file_tool:
            patterns.append(f"filesystem_tools.{file_tool}")
        node, _, _ = _make_node(real_agent_config, tree={}, node_config={"tools": ",".join(patterns)})
        names = {tool.name for tool in node.tools}
        assert names & {"read_file", "glob", "grep"} == ({file_tool} if file_tool else set())

        prompt = node._get_system_prompt()
        if file_tool is None:
            assert "## Project Business Knowledge" not in prompt
            assert "consider a targeted project-file lookup" not in prompt
        else:
            context = prompt.split("## Project Business Knowledge", 1)[1].split("## Explaining a Change", 1)[0]
            for name in ("read_file", "glob", "grep"):
                assert (f"Use `{name}`" in context) == (name == file_tool)
            assert (
                "When they are sufficient, answer through the metric workflow without a file-discovery preflight"
                in context
            )
            assert "File exploration is optional for any question" in context
            assert "identify a specific missing fact" in context
            assert "no need to re-read supplied background merely to repeat it" in context
            assert ("skip clearly unrelated files" in context) == (file_tool == "glob")
            assert "Stop once there is enough evidence to proceed" in context
            assert "Attribution says how much each part contributed, not why" in prompt

    @pytest.mark.parametrize("synced", [True, False])
    def test_semantic_object_search_is_mounted_only_with_objects_to_search(
        self, real_agent_config, mock_llm_create, synced
    ):
        from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode

        real_agent_config.agentic_nodes["ask_metrics"] = {
            "tools": "context_search_tools.search_metrics,context_search_tools.search_semantic_objects"
        }
        context_tools = _context_tools({"Sales": {"metrics": ["revenue"]}}, semantic_objects=synced)
        with (
            patch("datus.agent.node.ask_metrics_agentic_node.ContextSearchTools", return_value=context_tools),
            patch(
                "datus.agent.node.ask_metrics_agentic_node.trans_to_function_tool",
                side_effect=_fake_function_tool,
            ),
        ):
            node = AskMetricsAgenticNode(
                node_id="ask_metrics_test",
                description="Ask metrics",
                node_type=NodeType.TYPE_ASK_METRICS,
                agent_config=real_agent_config,
                node_name="ask_metrics",
            )

        names = [tool.name for tool in node.tools]
        assert "search_metrics" in names
        assert ("search_semantic_objects" in names) is synced

    def test_extract_subject_tree_ignores_non_dict_nodes(self):
        from datus.agent.node.ask_metrics_agentic_node import AskMetricsAgenticNode

        assert AskMetricsAgenticNode._extract_subject_tree_metric_entries(["not", "a", "tree"]) == []


def test_configured_project_skill_is_loadable(real_agent_config, mock_llm_create, tmp_path):
    from datus.agent.node.node_factory import create_interactive_node
    from datus.tools.skill_tools.skill_config import SkillConfig

    directory = tmp_path / "skills" / "guidance"
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text("---\nname: guidance\ndescription: Example\n---\nMetric guidance.")
    real_agent_config.skills_config = SkillConfig(directories=[str(directory.parent)])
    real_agent_config.agentic_nodes["reader"] = {"node_class": "ask_metrics", "skills": "guidance"}

    node = create_interactive_node("reader", real_agent_config)
    node._ensure_lazy_tools_mounted()
    assert "load_skill" in {tool.name for tool in node.tools}
    assert '<skill name="guidance">' in node._get_available_skills_context()
    assert "Metric guidance." in node.skill_func_tool.load_skill("guidance").result
