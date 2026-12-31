"""Analytics nodes retain host tool scope through creation and rebuilds."""

import pytest

from datus.agent.node.node import Node
from datus.agent.node.node_factory import create_interactive_node, create_node_input
from datus.configuration.node_type import NodeType
from datus.schemas.chat_agentic_node_models import ChatNodeInput

ONTOLOGY_TOOLS = {"describe_concept", "find_concept_paths"}


def _bind_ontology(config, datasource):
    models = config.path_manager.semantic_models_dir / datasource
    models.mkdir(parents=True, exist_ok=True)
    (models / "sales.yaml").write_text("version: 0.2.0.dev0\nname: sales\ndatasets: []\n")
    ontology = config.path_manager.ontology_dir
    ontology.mkdir(parents=True, exist_ok=True)
    (ontology / "shop.yaml").write_text("version: 0.2.0.dev0\nname: Shop\nontology: []\n")
    (ontology / "sales.mapping.yaml").write_text(
        "version: 0.2.0.dev0\nname: sales_mapping\n"
        "ontology_ref: {name: Shop, iri: ./shop.yaml}\n"
        f"semantic_model_ref: {{name: sales, iri: ../semantic_models/{datasource}/sales.yaml}}\n"
        "concept_mappings: []\n"
    )


@pytest.mark.parametrize("kind", ["analytics_explorer", "analytics_builder"])
@pytest.mark.parametrize("factory", ["interactive", "workflow"])
def test_analytics_scope_and_read_only_sql(real_agent_config, mock_llm_create, kind, factory):
    real_agent_config.agentic_nodes = {
        "team_analyst": {
            "node_class": kind,
            "tools": "db_tools.list_tables,db_tools.execute_sql,filesystem_tools.read_file",
            "subagents": "",
            "system_prompt": kind,
        }
    }
    if factory == "interactive":
        node = create_interactive_node("team_analyst", real_agent_config, execution_mode="workflow")
    else:
        node = Node.new_instance(
            "analytics", "Analytics", kind, agent_config=real_agent_config, node_name="team_analyst"
        )
    assert node.get_node_name() == "team_analyst"
    assert isinstance(create_node_input("Explore the data", node), ChatNodeInput)
    assert isinstance(NodeType.type_input(kind, {"user_message": "Explore the data"}), ChatNodeInput)
    for _ in range(2):
        names = {tool.name for tool in node.tools}
        assert {"list_tables", "execute_sql", "read_file"} <= names
        assert not names & {"write_file", "edit_file", "validate", "task", "bash", "describe_table"}
        result = node.db_func_tool.execute_sql("CREATE TABLE forbidden_write (id INTEGER)")
        assert result.success == 0
        node._rebuild_tools()
    prompt = node._get_system_prompt()
    assert "Analytics Role" in prompt
    assert "read-only" in prompt.lower()
    assert f"Working directory (`.`): `{real_agent_config.project_root}`" in prompt
    assert "Project resources (read-only):" not in prompt


@pytest.mark.parametrize("kind", ["analytics_explorer", "analytics_builder"])
@pytest.mark.parametrize("mode", ["interactive", "workflow"])
def test_analytics_interaction_tools_survive_data_tool_filter(real_agent_config, mock_llm_create, kind, mode):
    real_agent_config.agentic_nodes = {"analyst": {"node_class": kind, "tools": "filesystem_tools.read_file"}}
    node = create_interactive_node("analyst", real_agent_config, execution_mode=mode)
    for _ in range(2):
        names = {tool.name for tool in node.tools}
        assert ("ask_user" in names) == (mode == "interactive")
        assert {"todo_list", "todo_read", "todo_write", "todo_update"} <= names
        assert "read_file" in names
        assert "write_file" not in names
        node._rebuild_tools()


@pytest.mark.parametrize("kind", ["analytics_explorer", "analytics_builder"])
@pytest.mark.parametrize(
    "prompt_config", [{}, {"system_prompt": None}, {"system_prompt": ""}, {"system_prompt": "chat"}]
)
def test_analytics_prompt_default_and_custom_template(real_agent_config, mock_llm_create, kind, prompt_config):
    real_agent_config.agentic_nodes = {
        "custom_analyst": {"node_class": kind, "tools": "filesystem_tools.read_file", **prompt_config}
    }
    node = create_interactive_node("custom_analyst", real_agent_config, execution_mode="workflow")
    prompt = node._get_system_prompt()
    expected = prompt_config.get("system_prompt") or kind
    assert node.node_config["system_prompt"] == expected
    assert bool(prompt)
    assert ("Analytics Role" in prompt) == (expected == kind)


@pytest.mark.parametrize("kind", ["analytics_explorer", "analytics_builder"])
@pytest.mark.parametrize(
    "tools",
    [
        " filesystem_tools.read_file , , filesystem_tools.glob ",
        [" filesystem_tools.read_file ", "", "  ", "filesystem_tools.glob"],
        (" filesystem_tools.read_file ", "", "  ", "filesystem_tools.glob"),
    ],
)
def test_analytics_tool_sequence_keeps_exact_filter(real_agent_config, mock_llm_create, kind, tools):
    real_agent_config.agentic_nodes = {"analyst": {"node_class": kind, "tools": tools, "subagents": ""}}
    node = create_interactive_node("analyst", real_agent_config, execution_mode="workflow")
    for _ in range(2):
        names = {tool.name for tool in node.tools}
        assert {"read_file", "glob"} <= names
        assert not names & {"write_file", "edit_file", "grep"}
        node._rebuild_tools()


@pytest.mark.parametrize("kind", ["analytics_explorer", "analytics_builder"])
@pytest.mark.parametrize(
    "tools", [None, "db_tools.*,semantic_tools.*,filesystem_tools.*,bash_tools.*,sub_agent_tools.*"]
)
def test_analytics_defaults_and_wildcards_respect_type_policy(real_agent_config, mock_llm_create, kind, tools):
    from datus.tools.registry.contracts import tool_definition
    from datus.tools.registry.subagent_policy import tool_reference

    _bind_ontology(real_agent_config, real_agent_config.current_datasource)
    config = {"node_class": kind, "subagents": ""}
    if tools is not None:
        config["tools"] = tools
    real_agent_config.agentic_nodes = {"analyst": config}
    node = create_interactive_node("analyst", real_agent_config, execution_mode="interactive")
    catalog = {
        f"{family}.{method}"
        for family, group in tool_reference(kind)["tool_types"].items()
        for method in group["tools"]
    }
    for _ in range(2):
        definitions = [tool_definition(tool) for tool in node.tools]
        data_tools = {d.tool_id for d in definitions if d.access != "session" and d.category != "skills"}
        assert data_tools <= catalog
        assert {"db_tools.execute_sql", "filesystem_tools.read_file", "semantic_tools.query_metrics"} <= data_tools
        assert "semantic_tools.select_records" in data_tools
        assert {f"semantic_tools.{name}" for name in ONTOLOGY_TOOLS} <= data_tools
        assert ("filesystem_tools.write_file" in data_tools) == (kind == "analytics_builder")
        assert not data_tools & {"semantic_tools.validate", "filesystem_tools.delete_file"}
        assert "ask_user" in {tool.name for tool in node.tools}
        node._rebuild_tools()


@pytest.mark.parametrize("kind", ["analytics_explorer", "analytics_builder"])
@pytest.mark.parametrize(
    "config",
    [
        {"tools": "semantic_tools.*", "scoped_context": {"metrics": "Sales.revenue"}},
        {"tools": "semantic_tools.query_metrics,semantic_tools.compile_select,semantic_tools.validate"},
        {"tools": "semantic_tools.query_metrics,semantic_tools.list_existing_osi_semantic_models"},
    ],
    ids=["granted metrics", "named engine tools", "named model list"],
)
def test_a_turn_brings_back_no_tool_the_type_does_not_have(real_agent_config, mock_llm_create, kind, config):
    real_agent_config.agentic_nodes = {"analyst": {"node_class": kind, "subagents": "", **config}}
    node = create_interactive_node("analyst", real_agent_config, execution_mode="workflow")
    before = {tool.name for tool in node.tools}
    assert "query_metrics" in before
    node._prepare_turn_tools()
    after = {tool.name for tool in node.tools}
    assert not after & {"list_existing_osi_semantic_models", "compile_select", "validate"}
    assert before <= after


@pytest.mark.parametrize("kind", ["analytics_explorer", "analytics_builder"])
def test_analytics_mounts_select_records_only_scope(real_agent_config, mock_llm_create, kind):
    from datus.tools.permission.permission_config import PermissionConfig, PermissionRule
    from datus.tools.registry.contracts import tool_definition

    real_agent_config.restrict_tool_visibility = True
    real_agent_config.agentic_nodes = {
        "analyst": {"node_class": kind, "tools": "semantic_tools.select_records", "subagents": ""}
    }
    node = create_interactive_node("analyst", real_agent_config, execution_mode="workflow")
    assert "select_records" in node._visible_tool_names()
    _bind_ontology(real_agent_config, real_agent_config.current_datasource)
    denied = PermissionConfig(
        rules=[PermissionRule(tool="semantic_tools", pattern="select_records", permission="deny")]
    )
    node.permission_manager.switch_profile("dangerous", user_overrides=denied)
    node._prepare_turn_tools()
    assert "select_records" not in node._visible_tool_names()
    node.permission_manager.switch_profile("dangerous")
    for _ in range(2):
        node._prepare_turn_tools()
        definitions = [tool_definition(tool) for tool in node.tools]
        data_tools = {d.tool_id for d in definitions if d.access != "session" and d.category != "skills"}
        assert data_tools == {"semantic_tools.select_records"}
        node._rebuild_tools()


@pytest.mark.parametrize("kind", ["analytics_explorer", "analytics_builder"])
def test_analytics_ontology_follows_turn_datasource_without_creating_models(real_agent_config, mock_llm_create, kind):
    from datus.tools.proxy.proxy_tool import apply_proxy_tools

    _bind_ontology(real_agent_config, "other")
    current = real_agent_config.current_datasource
    empty_dir = real_agent_config.path_manager.semantic_models_dir / current
    real_agent_config.agentic_nodes = {"analyst": {"node_class": kind, "tools": "semantic_tools.*", "subagents": ""}}
    node = create_interactive_node("analyst", real_agent_config, execution_mode="workflow")
    assert not ONTOLOGY_TOOLS.intersection(node._visible_tool_names())
    assert {"list_metrics", "query_metrics", "get_metric"} <= node._visible_tool_names()
    assert node.semantic_tools.ontology_enabled is True
    assert not empty_dir.exists()

    apply_proxy_tools(node, ["semantic_tools.*"])
    query = next(tool for tool in node.tools if tool.name == "query_metrics")
    for datasource in ("other", current, "other"):
        real_agent_config.set_runtime_db_context(datasource=datasource)
        node._refresh_turn_tools(None)
        expected = ONTOLOGY_TOOLS if datasource == "other" else set()
        assert node._visible_tool_names() & ONTOLOGY_TOOLS == expected
        assert node.proxied_tool_names & ONTOLOGY_TOOLS == expected
        assert all(node.tool_registry.get(name) == "semantic_tools" for name in expected)
        assert next(tool for tool in node.tools if tool.name == "query_metrics") is query
        assert "validate_semantic" not in node._visible_tool_names()
        assert node.semantic_tools.ontology_enabled is True
        assert not empty_dir.exists()


@pytest.mark.parametrize("kind", ["analytics_explorer", "analytics_builder"])
@pytest.mark.parametrize("tools", ["", " ", []])
def test_explicit_empty_host_scope_does_not_restore_defaults(real_agent_config, mock_llm_create, kind, tools):
    from datus.tools.registry.contracts import tool_definition

    real_agent_config.agentic_nodes = {"analyst": {"node_class": kind, "tools": tools, "subagents": ""}}
    node = create_interactive_node("analyst", real_agent_config, execution_mode="interactive")
    for _ in range(2):
        definitions = [tool_definition(tool) for tool in node.tools]
        assert all(d.access == "session" or d.category == "skills" for d in definitions)
        assert "ask_user" in {tool.name for tool in node.tools}
        node._rebuild_tools()


def _seed_reference_sql(config):
    from datus.storage.reference_sql.store import ReferenceSqlRAG

    writer = ReferenceSqlRAG(config)
    writer.store_batch(
        [
            {
                "id": name,
                "name": name,
                "subject_path": path,
                "sql": sql,
                "summary": name,
                "search_text": name,
            }
            for name, path, sql in (
                ("allowed_query", ["Finance", "Revenue", "Monthly"], "SELECT 1 AS allowed_value"),
                ("private_query", ["Private", "Payroll", "Monthly"], "SELECT 2 AS private_value"),
            )
        ]
    )
    return writer


@pytest.mark.parametrize("kind", ["analytics_explorer", "analytics_builder"])
def test_analytics_reference_discovery_and_exact_read_keep_subject_scope(real_agent_config, mock_llm_create, kind):
    import json

    _seed_reference_sql(real_agent_config)
    real_agent_config.agentic_nodes = {
        "scoped_analyst": {"node_class": kind, "scoped_context": {"sqls": "Finance.Revenue"}}
    }
    node = create_interactive_node("scoped_analyst", real_agent_config, execution_mode="workflow")
    for _ in range(2):
        assert {"list_subject_tree", "search_reference_sql", "get_reference_sql"} <= {tool.name for tool in node.tools}
        context = node.context_search_tools
        tree = json.dumps(context.list_subject_tree().result)
        assert "allowed_query" in tree
        assert "private_query" not in tree
        allowed = context.get_reference_sql(["Finance", "Revenue", "Monthly"], "allowed_query")
        assert allowed.success == 1
        assert "allowed_value" in json.dumps(allowed.result)
        denied = context.get_reference_sql(["Private", "Payroll", "Monthly"], "private_query")
        assert denied.success == 0
        assert "private_value" not in json.dumps(denied.result)
        searched = context.search_reference_sql("private_query")
        assert searched.success == 1
        assert "private_value" not in json.dumps(searched.result)
        node._rebuild_tools()


@pytest.mark.parametrize("kind", ["analytics_explorer", "analytics_builder"])
def test_context_appearing_between_turns_keeps_exact_host_selection(real_agent_config, mock_llm_create, kind):
    real_agent_config.agentic_nodes = {
        "limited_analyst": {"node_class": kind, "tools": "context_search_tools.search_reference_sql"}
    }
    node = create_interactive_node("limited_analyst", real_agent_config, execution_mode="workflow")
    assert "search_reference_sql" not in {tool.name for tool in node.tools}
    _seed_reference_sql(real_agent_config)
    for _ in range(2):
        node._prepare_turn_tools()
        node._get_session_system_prompt()
        names = {tool.name for tool in node.tools}
        assert "search_reference_sql" in names
        assert not names & {"get_reference_sql", "list_subject_tree", "search_metrics", "search_semantic_objects"}
        node._rebuild_tools()
    # A restored node must preserve the same exact selection as a live one.
    restored = create_interactive_node("limited_analyst", real_agent_config, execution_mode="workflow")
    restored._prepare_turn_tools()
    restored._get_session_system_prompt()
    assert "search_reference_sql" in {tool.name for tool in restored.tools}
    assert "get_reference_sql" not in {tool.name for tool in restored.tools}


@pytest.mark.parametrize("kind", ["analytics_explorer", "analytics_builder"])
def test_all_context_readers_mount_when_providers_have_knowledge(real_agent_config, mock_llm_create, monkeypatch, kind):
    from datus.storage.semantic_dataset.store import SemanticDatasetRAG
    from datus.tools.func_tool.context_search import ContextSearchTools

    # Provider availability is independent of the type policy. The SQL tests
    # above exercise real scoped reads; here every optional provider is present.
    monkeypatch.setattr(ContextSearchTools, "has_metrics", property(lambda self: True))
    monkeypatch.setattr(ContextSearchTools, "has_reference_sql", property(lambda self: True))
    monkeypatch.setattr(SemanticDatasetRAG, "get_size", lambda self: 1)
    real_agent_config.agentic_nodes = {"analyst": {"node_class": kind, "subagents": ""}}
    node = create_interactive_node("analyst", real_agent_config, execution_mode="workflow")
    expected = {
        "list_subject_tree",
        "search_metrics",
        "search_reference_sql",
        "get_reference_sql",
        "search_semantic_objects",
    }
    for _ in range(2):
        assert expected <= {tool.name for tool in node.tools}
        assert node.context_search_tools.sub_agent_name == "analyst"
        node._system_prompt_snapshot_meta(None)
        assert expected <= {tool.name for tool in node.tools}
        node._rebuild_tools()


@pytest.mark.parametrize("kind", ["analytics_explorer", "analytics_builder"])
def test_subject_scope_does_not_narrow_supplied_read_only_file_root(real_agent_config, mock_llm_create, tmp_path, kind):
    files = tmp_path / "base-files"
    knowledge = files / "OtherSubject" / "rules.md"
    knowledge.parent.mkdir(parents=True)
    knowledge.write_text("Revenue excludes refunds.", encoding="utf-8")
    real_agent_config.agentic_nodes = {
        "analyst": {
            "node_class": kind,
            "workspace_root": str(files),
            "tools": "filesystem_tools.read_file,filesystem_tools.glob,filesystem_tools.grep",
            "scoped_context": {"sqls": "Finance.Revenue"},
        }
    }
    node = create_interactive_node("analyst", real_agent_config, execution_mode="workflow")
    for _ in range(2):
        result = node.filesystem_func_tool.read_file("OtherSubject/rules.md")
        assert result.success == 1
        assert "Revenue excludes refunds." in result.result
        names = {tool.name for tool in node.tools}
        assert {"read_file", "glob", "grep"} <= names
        assert not names & {"write_file", "edit_file", "delete_file"}
        node._rebuild_tools()


def test_builder_delegates_only_to_visual_generators_and_keeps_tools_on_rebuild(real_agent_config, mock_llm_create):
    real_agent_config.agentic_nodes = {"builder": {"node_class": "analytics_builder"}}
    node = create_interactive_node("builder", real_agent_config, execution_mode="workflow")
    assert node.sub_agent_task_tool._allowed_subagents == ["gen_visual_dashboard", "gen_visual_report"]
    for _ in range(2):
        assert "task" in {tool.name for tool in node.tools}
        node._rebuild_tools()
    real_agent_config.agentic_nodes["builder"]["subagents"] = "gen_visual_report,gen_job,semantic_modeling"
    restricted = create_interactive_node("builder", real_agent_config, execution_mode="workflow")
    assert restricted.sub_agent_task_tool._allowed_subagents == ["gen_visual_report"]


@pytest.mark.parametrize("kind", ["report", "dashboard"])
def test_visual_generator_uses_output_root_and_read_only_parent_scope(
    real_agent_config, mock_llm_create, tmp_path, kind
):
    output = tmp_path / "personal-files"
    output.mkdir()
    original_context = real_agent_config.project_root
    real_agent_config.artifact_output_root = str(output)
    real_agent_config.harden_sql_read_only()
    real_agent_config.agentic_nodes = {
        "builder": {
            "node_class": "analytics_builder",
            "db_read_only": True,
            "scoped_context": {"sqls": "Finance.Revenue"},
        },
        f"gen_visual_{kind}": {
            "node_class": f"gen_visual_{kind}",
            "db_read_only": True,
            "scoped_context": {"sqls": "Finance.Revenue"},
            "tools": "db_tools.execute_sql,filesystem_tools.read_file",
        },
    }
    parent = create_interactive_node("builder", real_agent_config, execution_mode="workflow")
    child = parent.sub_agent_task_tool._create_node(f"gen_visual_{kind}")
    assert child._resolve_workspace_root() == str(output)
    assert child.db_func_tool.execute_sql("CREATE TABLE forbidden_write (id INTEGER)").success == 0
    assert real_agent_config.project_root == original_context
    # The host's allocator supplies an ordinary slug to the generic tools.
    real_agent_config.artifact_slug_factory = lambda artifact_kind, semantic: f"allocated_{artifact_kind}_{semantic}"
    from types import SimpleNamespace

    child._prepare_artifacts(SimpleNamespace(user_message="Monthly sales analysis"))
    tools = child.artifact_tools
    result = getattr(tools, f"start_new_{kind}")("sales", "Sales", "Monthly sales analysis")
    assert result.success == 1
    assert (output / f"{kind}s" / f"allocated_{kind}_sales" / "manifest.json").is_file()
    denied = child.filesystem_func_tool.write_file(f"{kind}s/allocated_{kind}_sales/queries/fake.json", "{}")
    assert denied.success == 0
    assert child.filesystem_func_tool.write_file("outside.md", "invalid").success == 0
    assert parent.filesystem_func_tool.write_file(str(tmp_path / "outside.md"), "invalid").success == 0
    assert parent.filesystem_func_tool.write_file(f"{kind}s/allocated_{kind}_sales/render/data.json", "{}").success == 0
    effective = parent.sub_agent_task_tool._resolve_effective_sub_agent_config(f"gen_visual_{kind}")
    assert effective.db_read_only is True


def test_host_scoped_session_root_is_not_scoped_twice(real_agent_config, mock_llm_create, tmp_path):
    sessions = tmp_path / "already-isolated" / "sessions"
    real_agent_config.session_dir = str(sessions)
    real_agent_config.session_dir_scoped = True
    real_agent_config.agentic_nodes = {"builder": {"node_class": "analytics_builder"}}
    node = create_interactive_node("builder", real_agent_config, execution_mode="workflow", scope="alice")
    assert node.session_manager.session_dir == str(sessions)


@pytest.mark.parametrize(
    "configured,expected",
    [
        (None, ["gen_visual_dashboard", "gen_visual_report"]),
        ("", []),
        ("  ", []),
        (", ,", []),
        (" gen_visual_report , gen_visual_report , gen_job ", ["gen_visual_report"]),
        ("*", ["gen_visual_dashboard", "gen_visual_report"]),
        ("gen_job, *", ["gen_visual_dashboard", "gen_visual_report"]),
    ],
)
def test_builder_normalizes_subagents_without_widening_empty_selection(
    real_agent_config, mock_llm_create, configured, expected
):
    real_agent_config.agentic_nodes = {"builder": {"node_class": "analytics_builder", "subagents": configured}}
    node = create_interactive_node("builder", real_agent_config, execution_mode="workflow")
    selected = node.sub_agent_task_tool._allowed_subagents if node.sub_agent_task_tool else []
    assert selected == expected


@pytest.mark.parametrize("kind", ["report", "dashboard"])
@pytest.mark.parametrize("child_read_only", [None, False])
@pytest.mark.parametrize("parent_class", ["analytics_builder", "chat"])
def test_visual_child_inherits_effective_parent_read_only_policy(
    real_agent_config, mock_llm_create, kind, child_read_only, parent_class
):
    real_agent_config.agentic_nodes = {
        "parent": {"node_class": parent_class, "subagents": f"gen_visual_{kind}"},
        f"gen_visual_{kind}": {"node_class": f"gen_visual_{kind}", "db_read_only": child_read_only},
    }
    parent = create_interactive_node("parent", real_agent_config, execution_mode="workflow")
    from datus.configuration.scoped_context_overrides import effective_subagent

    effective = parent.sub_agent_task_tool._resolve_effective_sub_agent_config(f"gen_visual_{kind}")
    with effective_subagent(f"gen_visual_{kind}", effective):
        child = parent.sub_agent_task_tool._create_node(f"gen_visual_{kind}")
    assert parent.db_func_tool.read_only is (parent_class == "analytics_builder")
    assert child.db_func_tool.read_only is parent.db_func_tool.read_only


def test_plan_mode_is_builder_only_without_removing_explorer_todos(real_agent_config, mock_llm_create):
    from datus.agent.node.analytics_agentic_node import AnalyticsBuilderAgenticNode, AnalyticsExplorerAgenticNode

    todo_names = {"todo_list", "todo_read", "todo_write", "todo_update"}
    observed = {}
    for node_cls in (AnalyticsExplorerAgenticNode, AnalyticsBuilderAgenticNode):
        node = create_interactive_node(node_cls.NODE_NAME, real_agent_config, execution_mode="interactive")
        assert isinstance(node, node_cls)
        node.input = ChatNodeInput(user_message="Plan the analysis", plan_mode=True)
        node._prepare_turn_tools()
        node._build_enhanced_message(node.input)
        names = {tool.name for tool in node.tools}
        assert todo_names <= names, node_cls.NODE_NAME
        observed[node_cls.NODE_NAME] = (node_cls.ALLOW_PLAN_MODE, "confirm_plan" in names, node.is_in_plan_mode())
    assert observed == {"analytics_explorer": (False, False, False), "analytics_builder": (True, True, True)}
