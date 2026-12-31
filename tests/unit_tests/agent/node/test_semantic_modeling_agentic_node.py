# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Tests for the unified semantic modeling subagent."""

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from datus.agent.node import semantic_authoring
from datus.schemas.action_history import ActionHistoryManager
from datus.schemas.semantic_agentic_node_models import SemanticNodeInput
from tests.unit_tests.mock_llm_model import MockLLMResponse, MockToolCall, build_simple_response
from tests.unit_tests.semantic_plan_support import plan_writer


@pytest.fixture(autouse=True)
def _accept_any_authoring_document(monkeypatch):
    """These drive the node, not the validator, which is covered on its own."""
    monkeypatch.setattr(semantic_authoring, "validate_osi_authoring_document", lambda document, **kwargs: None)


def _stream_call_count(mock_llm_create) -> int:
    return sum(1 for call in mock_llm_create.call_history if call.get("method") == "generate_with_tools_stream")


def _record_current_compiled_evidence(node, target):
    names = node._semantic_validation_metric_names()
    catalog = {name: {"name": name, "kind": "aggregate", "datasets": ["orders"], "measures": [name]} for name in names}
    assert (
        node.generation_evidence.record_compiled_validation(
            {
                "artifact_sha256": {str(target.resolve()): "sha256:" + hashlib.sha256(target.read_bytes()).hexdigest()},
                "compiled_metrics": list(catalog.values()),
                "compiled_metric_digests": {
                    name: "sha256:" + hashlib.sha256(name.encode()).hexdigest() for name in names
                },
            },
            metric_names=names,
        )
        is True
    )
    return catalog


def test_loaded_database_references_are_readable_without_loading_them_into_the_prompt(
    real_agent_config, mock_llm_create, tmp_path, tmp_path_factory, monkeypatch
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.tools.skill_tools.skill_config import SkillConfig
    from datus.tools.skill_tools.skill_manager import SkillManager

    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    node.node_config["workspace_root"] = str(workspace)
    filesystem = node._make_filesystem_tool(strict=True)
    name = node._get_database_skill_candidates()[0]
    resource_root = tmp_path_factory.mktemp("adapter_bundle")
    bundle = resource_root / name
    (bundle / "references").mkdir(parents=True)
    (bundle / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Query rules\n---\n"
        "# Query rules\nFor imports, read [Loading](references/data-loading.md).\n"
    )
    reference = bundle / "references/data-loading.md"
    reference.write_text("# Loading details\nINSERT INTO target SELECT * FROM files;\n")
    outside = resource_root / "outside.md"
    outside.write_text("Outside the loaded bundle")
    (bundle / "references/escape.md").symlink_to(outside)
    node.skill_manager = SkillManager(config=SkillConfig(directories=[str(bundle.parent)]))
    monkeypatch.setattr(node, "_get_required_skills", lambda: [])

    assert not filesystem.read_file(str(reference)).success
    prompt = node._inject_required_skills("Build metrics from supplied ETL")
    assert f"<skill_location>{bundle}</skill_location>" in prompt
    assert "Loading details" not in prompt
    assert filesystem.read_file(str(reference)).result == reference.read_text()
    assert filesystem._classify(str(reference)).read_only
    assert not filesystem.write_file(str(reference), "Changed").success
    assert not filesystem.read_file(str(bundle / "references/escape.md")).success
    sql = bundle / "references/example.sql"
    sql.write_text("SELECT 1 AS n")
    assert filesystem.read_file(str(sql)).result == sql.read_text()
    policy = node._make_filesystem_policy()
    assert bundle in policy.allowlist_provider().read


def test_unified_dosi_node_composes_existing_authoring_surfaces(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    node.input = SemanticNodeInput(
        user_message=(
            "Create the order dataset and its revenue metric using `sql/order ETL.sql`.\n"
            "SELECT region, SUM(amount) AS revenue FROM orders GROUP BY region;"
        )
    )
    message = node._build_enhanced_message(node.input)
    assert node.input.user_message in message
    assert "If this turn requires a mutation" in message
    assert "Supply the exact model path" in message
    assert "Use list_existing_osi_semantic_models to discover model files" in message
    tool_names = {tool.name for tool in node.tools}

    assert node.get_node_name() == "semantic_modeling"
    assert {
        "list_existing_osi_semantic_models",
        "list_tables",
        "describe_table",
        "execute_sql",
        "materialize_verify",
        "read_file",
        "edit_file",
        "upsert_osi_datasets",
        "delete_osi_datasets",
        "upsert_osi_metrics",
        "delete_osi_metrics",
        "glob",
        "grep",
        "validate",
        "write_semantic_model_plan_file",
    }.issubset(tool_names)
    assert {
        "write_file",
        "delete_file",
        "load_file_as_table",
        "import_database_file",
        "bash",
        "task",
    }.isdisjoint(tool_names)
    assert node.db_func_tool.read_only is True
    assert node._get_required_skills() == ["dosi-modeling"]

    with patch("datus.storage.metric.store.MetricStorage.get_subject_tree_flat") as subject_tree_lookup:
        prompt = node._get_system_prompt(template_context=node._prepare_template_context(node.input))
    subject_tree_lookup.assert_not_called()
    assert "Resolve one model file" in prompt
    assert "The first operation on an existing file selects it for the turn" in prompt
    assert "pass the intended name as `create_model_name`" in prompt
    assert "Build and change a semantic model" in prompt
    assert '<required_skill name="dosi-modeling">' in prompt
    node._populate_tool_registry()
    assert node.tool_registry.get("materialize_verify") == "semantic_tools"
    from datus.tools.registry.contracts import tool_definition

    for name in (
        "upsert_osi_metrics",
        "delete_osi_metrics",
        "upsert_osi_datasets",
        "delete_osi_datasets",
        "delete_osi_semantic_model",
    ):
        mounted = next(tool for tool in node.tools if tool.name == name)
        assert tool_definition(mounted).tool_id == f"semantic_tools.{name}"
        assert node.tool_registry.get(name) == "semantic_tools"

    assert "ensure_metric_uids" not in tool_names


@pytest.mark.parametrize(
    "tools_config", [None, "semantic_tools.*", "*", "semantic_tools.write_semantic_model_plan_file"]
)
def test_plan_file_tool_available_with_default_and_wildcard_configs(real_agent_config, mock_llm_create, tools_config):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    config = real_agent_config.agentic_nodes.setdefault("semantic_modeling", {})
    if tools_config is None:
        config.pop("tools", None)
    else:
        config["tools"] = tools_config

    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    assert sum(tool.name == "write_semantic_model_plan_file" for tool in node.tools) == 1
    node._populate_tool_registry()
    assert node.tool_registry.get("write_semantic_model_plan_file") == "semantic_tools"


def test_unselected_guidance_respects_discovery_permission(real_agent_config, mock_llm_create):
    denied = "list_existing_osi_semantic_models"
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.tools.permission.permission_config import PermissionConfig

    real_agent_config.permissions_config = PermissionConfig.from_dict(
        {
            "default_permission": "allow",
            "rules": [{"tool": "semantic_tools", "pattern": denied, "permission": "deny"}],
        }
    )
    real_agent_config.restrict_tool_visibility = True
    real_agent_config.workflow_permission_profile = "normal"
    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    message = node._build_enhanced_message(SemanticNodeInput(user_message="Update sales"))
    assert "Supply the exact model path" in message
    assert denied not in message


def test_plan_file_uses_project_root_for_vscode_source(real_agent_config, mock_llm_create, tmp_path, monkeypatch):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from tests.unit_tests.semantic_plan_support import select_plan_model

    daemon_cwd = tmp_path / "daemon"
    daemon_cwd.mkdir()
    monkeypatch.chdir(daemon_cwd)
    real_agent_config._client_source = "vscode"
    real_agent_config.agentic_nodes.setdefault("semantic_modeling", {})["tools"] = (
        "semantic_tools,semantic_tools.write_semantic_model_plan_file"
    )

    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    assert node._resolve_workspace_root() == "."
    assert "write_semantic_model_plan_file" in {tool.name for tool in node.tools}
    node._populate_tool_registry()
    assert node.tool_registry.get("write_semantic_model_plan_file") == "semantic_tools"

    model_path = (
        real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource) / "sales_model.yaml"
    )
    select_plan_model(node.osi_target_state, model_path, "sales_model")
    result = node.semantic_plan_file_tool.write_semantic_model_plan_file("sales_model", '{"summary":"plan"}')

    assert result.success == 1
    assert (Path(real_agent_config.project_root) / result.result["path"]).is_file()
    assert not (daemon_cwd / result.result["path"]).exists()


@pytest.mark.parametrize("override_workspace", [False, True])
def test_returned_plan_path_is_readable_only_for_selected_chat_target(
    real_agent_config, mock_llm_create, tmp_path, override_workspace
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    root = Path(real_agent_config.project_root)
    workspace = root
    if override_workspace:
        workspace = tmp_path / "authoring"
        workspace.mkdir()
        real_agent_config.agentic_nodes["semantic_modeling"]["workspace_root"] = str(workspace)
    (workspace / "reference.txt").write_text("workspace reference")

    def select(chat, model, owner="owner"):
        node = SemanticModelingAgenticNode(
            agent_config=real_agent_config, execution_mode="workflow", session_id=chat, scope=owner
        )
        assert node.list_existing_osi_semantic_models().success == 1
        assert node.plan_osi_semantic_model_target(semantic_model_name=model, fact_tables=["orders"]).success == 1
        return node

    author = select("first", "sales")
    saved = author.semantic_plan_file_tool.write_semantic_model_plan_file("sales", {"summary": "Review sales"})
    assert saved.success == 1, saved.error
    path = saved.result["path"]
    assert not Path(path).is_absolute()
    for reader in (author, select("first", "sales")):
        fs = reader.filesystem_func_tool
        assert fs.read_file("reference.txt").result == "workspace reference"
        read = fs.read_file(path)
        assert read.success == 1, read.error
        assert json.loads(read.result)["plan"]["summary"] == "Review sales"
        assert fs.read_file(path, limit=1).result == "1: {"
        assert not fs.edit_file(path, "Review sales", "Changed").success

    plan = root / path
    for reader in (select("second", "sales"), select("first", "other"), select("first", "sales", "another-owner")):
        assert not reader.filesystem_func_tool.read_file(path).success
        assert not reader.filesystem_func_tool.read_file(str(plan)).success
    secret = root / ".datus/private.txt"
    secret.write_text("private")
    assert not fs.read_file(str(secret)).success
    assert json.loads(plan.read_text())["plan"]["summary"] == "Review sales"
    plan.unlink()
    plan.symlink_to(workspace / "reference.txt")
    assert not fs.read_file(path).success


def test_search_from_containing_workspace_excludes_other_chat_plans(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from tests.unit_tests.semantic_plan_support import select_plan_model

    root = Path(real_agent_config.project_root)
    real_agent_config.agentic_nodes["semantic_modeling"]["workspace_root"] = str(root.parent)
    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow", session_id="current")
    select_plan_model(
        node.osi_target_state,
        real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource) / "sales.yaml",
        "sales",
    )
    own = node.semantic_plan_file_tool.write_semantic_model_plan_file("sales", {"summary": "Review local"})
    foreign = plan_writer(root, chat_id="foreign").write_semantic_model_plan_file(
        "sales", {"summary": "Review foreign"}
    )
    assert own.success == foreign.success == 1
    fs = node.filesystem_func_tool
    listed = fs.glob("**/semantic-model-plan.json")
    matches = fs.grep("Review (local|foreign)", include="semantic-model-plan.json")
    assert listed.success == matches.success == 1
    own_path = str(Path(root.name) / own.result["path"])
    assert listed.result["files"] == [own_path]
    assert [match["file"] for match in matches.result["matches"]] == [own_path]
    assert "Review local" in matches.result["matches"][0]["content"]
    assert "Review foreign" not in matches.result["matches"][0]["content"]


def test_semantic_modeling_db_tools_reject_writes_even_with_mutable_datasource(
    mutable_real_agent_config, mock_llm_create
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    node = SemanticModelingAgenticNode(agent_config=mutable_real_agent_config, execution_mode="workflow")

    assert node.db_func_tool.read_only is True
    assert node.db_func_tool.execute_sql("SELECT 1").success == 1
    refused = node.db_func_tool.execute_sql("CREATE TABLE semantic_plan_probe (id INTEGER)")
    assert refused.success == 0
    assert "read-only" in refused.error


def test_resumed_session_rebuilds_legacy_key_policy_and_caches_current_skill(
    real_agent_config, mock_llm_create, tmp_path, monkeypatch
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.models.session_manager import SessionManager

    monkeypatch.setattr(
        semantic_authoring,
        "authoring_prompt_snapshot_meta",
        lambda *_args: {"datus_extension_version": "1.5"},
    )
    node = SemanticModelingAgenticNode(
        agent_config=real_agent_config, execution_mode="workflow", session_id="semantic_session"
    )
    node.input = SemanticNodeInput(user_message="Update the order dataset")
    node._session_manager = SessionManager(session_dir=str(tmp_path))
    old_meta = node._system_prompt_snapshot_meta(None)
    old_meta["semantic_target_scope"] = "agent_bound_v3"
    node.session_manager.save_system_prompt_snapshot(
        node.session_id, "Declare a new key only after full-table validation.", old_meta
    )

    context = node._prepare_template_context(node.input)
    with patch.object(node, "_get_system_prompt", wraps=node._get_system_prompt) as build_prompt:
        prompt = node._get_session_system_prompt(template_context=context)

        assert '<required_skill name="dosi-modeling">' in prompt
        assert "Trace the requested outputs together" in prompt
        assert node.session_manager.load_system_prompt_snapshot(node.session_id)["prompt"] == prompt
        assert node._get_session_system_prompt(template_context=context) == prompt
        build_prompt.assert_called_once()
        node.execution_mode = "interactive"
        interactive_prompt = node._get_session_system_prompt(
            template_context=node._prepare_template_context(node.input)
        )
        assert "reply in natural Markdown" in interactive_prompt
        assert "reply in natural Markdown" not in prompt
        assert build_prompt.call_count == 2


def test_datasets_only_scope_hides_metric_mutations_and_updates_prompt(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    node = SemanticModelingAgenticNode(
        agent_config=real_agent_config,
        execution_mode="workflow",
        authoring_scope="datasets",
    )
    node.input = SemanticNodeInput(user_message="Create reusable order datasets", authoring_scope="datasets")

    tool_names = {tool.name for tool in node.tools}
    assert {"upsert_osi_datasets", "delete_osi_datasets", "edit_file"}.issubset(tool_names)
    assert {"upsert_osi_metrics", "delete_osi_metrics", "delete_osi_semantic_model"}.isdisjoint(tool_names)

    prompt = node._get_system_prompt(template_context=node._prepare_template_context(node.input))
    assert "This run is datasets-only" in prompt
    assert "Do not author metrics in this datasets-only run" in prompt
    assert "Keep all existing metric definitions unchanged" in prompt


def test_node_factory_applies_datasets_only_scope_before_tool_setup(real_agent_config, mock_llm_create):
    from datus.agent.node import Node
    from datus.configuration.node_type import NodeType

    input_data = SemanticNodeInput(user_message="Create reusable order datasets", authoring_scope="datasets")

    node = Node.new_instance(
        node_id="semantic_node",
        description="dataset authoring",
        node_type=NodeType.TYPE_SEMANTIC,
        input_data=input_data,
        agent_config=real_agent_config,
        node_name="semantic_modeling",
    )

    assert node.authoring_scope == "datasets"
    assert node.input is input_data
    assert {"upsert_osi_metrics", "delete_osi_metrics"}.isdisjoint(tool.name for tool in node.tools)


def test_invalid_authoring_scope_uses_structured_error(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.utils.exceptions import DatusException, ErrorCode

    with pytest.raises(DatusException) as exc_info:
        SemanticModelingAgenticNode(
            agent_config=real_agent_config,
            execution_mode="workflow",
            authoring_scope="metrics",
        )

    assert exc_info.value.code == ErrorCode.COMMON_UNSUPPORTED
    assert "authoring_scope" in str(exc_info.value)
    assert "metrics" in str(exc_info.value)


def test_datasets_only_scope_rolls_back_metric_changes_made_through_edit_file(
    real_agent_config,
    mock_llm_create,
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.agent.node.stream_run_context import StreamRunContext

    model_dir = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / "orders.yml"
    original = """version: 0.3.0.dev0
name: orders_model
datasets: []
relationships: []
metrics:
  - name: order_count
    expression:
      dialects: [{dialect: SQLITE, expression: 'COUNT(*)'}]
"""
    target.write_text(original, encoding="utf-8")
    node = SemanticModelingAgenticNode(
        agent_config=real_agent_config,
        execution_mode="workflow",
        authoring_scope="datasets",
    )
    node.input = SemanticNodeInput(user_message="Update order relationships", authoring_scope="datasets")
    node.osi_target_state.select(
        {
            "semantic_model_name": "orders_model",
            "semantic_model_file": f"subject/semantic_models/{real_agent_config.current_datasource}/orders.yml",
            "absolute_path": str(target.resolve()),
            "artifact_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        },
        mode="planned",
    )

    edit_result = node.filesystem_func_tool.edit_file(
        str(target),
        "name: order_count",
        "name: changed_order_count",
    )
    assert edit_result.success == 1

    ctx = StreamRunContext(user_input=node.input, action_history_manager=ActionHistoryManager())
    submitted = node.authoring_session.submit_semantic_delivery("generated", "Updated relationships")
    assert submitted.success == 1, submitted.error
    with pytest.raises(RuntimeError, match="Datasets-only semantic_modeling cannot"):
        node._build_success_result(ctx)

    assert target.read_text(encoding="utf-8") == original


def test_interactive_prompt_asks_only_about_genuine_ambiguities(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="interactive")
    node.input = SemanticNodeInput(user_message="Create a revenue metric from SQL")

    prompt = node._get_system_prompt(template_context=node._prepare_template_context(node.input))

    assert "multiple materially different interpretations remain plausible" in prompt
    assert "Combine genuine target and business ambiguities" in prompt
    assert "Use an explicit existing path" in prompt


def test_legacy_planner_reserves_the_exact_path_for_dataset_creation(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")

    planned = node.plan_osi_semantic_model_target(semantic_model_name="orders")
    assert planned.success == 1
    assert node.osi_target_state.planned["semantic_model_name"] == "orders"
    path = planned.result["semantic_model_file"]
    model = Path(real_agent_config.project_root) / path
    assert not model.exists()

    editor = node.semantic_model_editing_tools
    datasets = [{"name": "orders", "source": "main.orders", "fields": []}]
    typo = model.with_name("ordres.yml")
    rejected = editor.upsert_osi_datasets(str(typo), datasets)
    assert rejected.success == 0 and "refusing target" in rejected.error
    assert not typo.exists()

    result = editor.upsert_osi_datasets(path, datasets)
    assert result.success == 1, result.error
    document = yaml.safe_load(model.read_bytes())
    assert document["name"] == "orders"
    assert document["datasets"] == datasets


def test_unified_dosi_selects_existing_model_once_for_dataset_and_metric_changes(
    real_agent_config,
    mock_llm_create,
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    model_dir = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / "commerce.yml"
    target.write_text(
        """version: 0.3.0.dev0
name: commerce
datasets:
  - name: orders
    source: analytics.orders
    fields: []
relationships: []
metrics: []
""",
        encoding="utf-8",
    )
    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")

    dataset = {
        "name": "orders",
        "source": "analytics.orders",
        "fields": [
            {
                "name": "amount",
                "expression": {"dialects": [{"dialect": "STARROCKS", "expression": "amount"}]},
            }
        ],
    }
    updated = node.semantic_model_editing_tools.upsert_osi_datasets(str(target), json.dumps([dataset]))
    assert updated.success == 1
    assert node.osi_target_state.target_mutated is True

    assert node.osi_target_state.bound["absolute_path"] == str(target.resolve())
    assert node.semantic_tools._selected_semantic_model_path() == str(target.resolve())

    metric = {
        "name": "order_count",
        "expression": {"dialects": [{"dialect": "STARROCKS", "expression": "COUNT(*)"}]},
    }
    metric_result = node.semantic_model_editing_tools.upsert_osi_metrics(str(target), json.dumps([metric]))
    assert metric_result.success == 1
    assert node.osi_target_state.touched_metric_names == ["order_count"]


def test_unified_dosi_explicitly_creates_a_model_for_dataset_and_metric_changes(
    real_agent_config,
    mock_llm_create,
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")

    model_dir = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
    target = str(model_dir / "commerce.yml")
    missing = node.filesystem_func_tool.edit_file(target, "before", "after")
    assert not missing.success
    assert "file not found" in missing.error
    assert not Path(target).exists()

    dataset_result = node.semantic_model_editing_tools.upsert_osi_datasets(
        target,
        json.dumps(
            [
                {
                    "name": "orders",
                    "source": "analytics.orders",
                    "fields": [
                        {
                            "name": "amount",
                            "expression": {"dialects": [{"dialect": "STARROCKS", "expression": "amount"}]},
                        }
                    ],
                }
            ]
        ),
        create_model_name="commerce",
    )
    metric_result = node.semantic_model_editing_tools.upsert_osi_metrics(
        target,
        json.dumps(
            [
                {
                    "name": "revenue",
                    "expression": {"dialects": [{"dialect": "STARROCKS", "expression": "SUM(orders.amount)"}]},
                }
            ]
        ),
    )

    assert dataset_result.success == 1
    assert metric_result.success == 1
    assert node.osi_target_state.planned["semantic_model_name"] == "commerce"
    assert node.osi_target_state.touched_metric_names == ["revenue"]


def test_unified_dosi_keeps_the_first_successfully_selected_target(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")

    assert node.list_existing_osi_semantic_models().success == 1
    first = node.plan_osi_semantic_model_target(semantic_model_name="commerce")
    assert first.success == 1

    second = node.plan_osi_semantic_model_target(semantic_model_name="support")
    assert second.success == 0
    assert second.result["code"] == "semantic_model_target_already_selected"
    assert node.osi_target_state.selected["semantic_model_name"] == "commerce"


def test_factory_creates_unified_semantic_modeling_node(real_agent_config, mock_llm_create):
    from datus.agent.node.node_factory import create_interactive_node, create_node_input
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    node = create_interactive_node("semantic_modeling", real_agent_config, execution_mode="workflow")
    assert isinstance(node, SemanticModelingAgenticNode)
    node_input = create_node_input("Update orders", node)
    assert isinstance(node_input, SemanticNodeInput)


@pytest.mark.parametrize(
    ("execution_mode", "bind_target"), [("workflow", False), ("workflow", True), ("interactive", True)]
)
def test_generated_delivery_requires_modified_target(real_agent_config, mock_llm_create, execution_mode, bind_target):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode=execution_mode)
    node.input = SemanticNodeInput(user_message="Update the orders dataset")
    node._finalize_selected_osi_artifact = MagicMock()
    if bind_target:
        target = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource) / "orders.yml"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("name: orders\ndatasets: []\n")
        node.osi_target_state.select(
            {
                "semantic_model_name": "orders",
                "semantic_model_file": target.name,
                "absolute_path": str(target),
                "artifact_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            },
            mode="bound",
        )
    submitted = node.authoring_session.submit_semantic_delivery("generated", "Updated orders")
    assert submitted.success == 0
    assert "submit skipped" in submitted.error
    assert node.authoring_session.delivery_state() == {"delivery": None, "delivery_stale": False}

    node._finalize_selected_osi_artifact.assert_not_called()
    assert not (Path(real_agent_config.project_root) / ".datus/semantic-model-plans").exists()


@pytest.mark.asyncio
async def test_closing_stream_finishes_parent_cleanup_before_recording_outcome(
    real_agent_config, mock_llm_create, tmp_path, monkeypatch
):
    from datus.agent.node.semantic_authoring_agentic_node import SemanticAuthoringAgenticNode
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    node.semantic_plan_file_tool = plan_writer(tmp_path)
    saved = node.semantic_plan_file_tool.write_semantic_model_plan_file("sales", {"summary": "Accepted plan"})
    target = tmp_path / saved.result["path"]
    outcomes_at_parent_close = []
    action = ActionHistoryManager()

    async def parent_stream(_node, _manager):
        try:
            yield action
        finally:
            outcomes_at_parent_close.append(json.loads(target.read_text())["plan"].get("execution"))

    monkeypatch.setattr(SemanticAuthoringAgenticNode, "execute_stream", parent_stream)
    stream = node.execute_stream()
    assert await anext(stream) is action
    await stream.aclose()

    assert outcomes_at_parent_close == [None]
    assert json.loads(target.read_text())["plan"]["execution"] == "not_applied"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True], ids=["open", "cancelled"])
@pytest.mark.parametrize("delivery_denied", [False, True], ids=["delivery-allowed", "delivery-denied"])
@pytest.mark.parametrize(
    ("save_plan", "pending_kb", "expected"),
    [(True, False, False), (False, False, True), (True, True, True)],
    ids=["plan-only", "no-plan", "pending-delivery"],
)
async def test_blank_response_retry_respects_saved_plan_and_cancellation(
    real_agent_config,
    mock_llm_create,
    tmp_path,
    monkeypatch,
    save_plan,
    pending_kb,
    expected,
    delivery_denied,
    cancelled,
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.agent.node.stream_run_context import StreamRunContext

    node = SemanticModelingAgenticNode(agent_config=real_agent_config)
    try:
        monkeypatch.setattr(node, "_delivery_denied", lambda: delivery_denied)
        node.semantic_plan_file_tool = plan_writer(tmp_path)
        if save_plan:
            node.semantic_plan_file_tool.write_semantic_model_plan_file("sales", {"summary": "Review sales"})
        assert bool(node.semantic_plan_file_tool.saved_plan_path) is save_plan
        if pending_kb:
            node.osi_target_state.touched_metric_names = ["revenue"]

        if cancelled:
            node.semantic_plan_file_tool.cancel_turn()

        ctx = StreamRunContext(
            user_input=SemanticNodeInput(user_message="Plan the sales model"),
            action_history_manager=ActionHistoryManager(),
            response_content="  \n",
        )
        assert node._get_retry_policy().should_retry(ctx) is (expected and not cancelled)
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_retries_unsupported_outcome_once_before_finalizing(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    mock_llm_create.reset(
        responses=[
            build_simple_response("The semantic model is complete and validated."),
            MockLLMResponse(
                content="",
                tool_calls=[
                    MockToolCall(
                        "submit_semantic_delivery",
                        {"status": "skipped", "output": "Already current.", "skip_reason": "no_semantic_change"},
                    )
                ],
            ),
        ]
    )
    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    node.input = SemanticNodeInput(user_message="Update the orders dataset")
    node._finalize_selected_osi_artifact = MagicMock(return_value="subject/semantic_models/warehouse/orders.yml")

    actions = [action async for action in node.execute_stream(ActionHistoryManager())]

    assert _stream_call_count(mock_llm_create) == 2
    assert "Confirm the outcome of this turn" in mock_llm_create.call_history[-1]["prompt"]
    assert mock_llm_create.call_history[-1]["tools"]
    assert actions[-1].output["success"] is True
    assert actions[-1].output["status"] == "skipped"
    node._finalize_selected_osi_artifact.assert_not_called()


@pytest.mark.asyncio
async def test_retries_compile_diagnostic_reported_as_a_blocker(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    diagnostic = "The average_order_value expression does not match its derive formula."
    target = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource) / "orders.yml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "version: 0.2.0.dev0\nname: orders\ndescription: Before repair\n"
        "datasets:\n  - name: orders\n    source: orders\n    fields: []\n"
    )
    mock_llm_create.reset(
        responses=[
            build_simple_response(
                json.dumps({"status": "blocked", "blocker_code": "derive_expression_mismatch", "output": diagnostic})
            ),
            MockLLMResponse(
                content=json.dumps({"status": "generated", "output": "Repaired average_order_value"}),
                tool_calls=[
                    MockToolCall(
                        "edit_file",
                        {"path": str(target), "old_string": "Before repair", "new_string": "After repair"},
                    ),
                ],
            ),
        ]
    )
    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    node.tools = [tool for tool in node.tools if tool.name != "submit_semantic_delivery"]
    node.input = SemanticNodeInput(user_message="Update the average order value metric")
    node._finalize_selected_osi_artifact = MagicMock(return_value="subject/semantic_models/warehouse/orders.yml")

    actions = [action async for action in node.execute_stream(ActionHistoryManager())]

    assert _stream_call_count(mock_llm_create) == 2
    assert diagnostic in mock_llm_create.call_history[-1]["prompt"]
    assert "upsert_osi_metrics" in mock_llm_create.call_history[-1]["tools"]
    assert actions[-1].output["success"] is True
    assert actions[-1].output["status"] == "generated"
    node._finalize_selected_osi_artifact.assert_called_once_with()


@pytest.mark.parametrize("retry_content", ['{"status":"blocked","blocker_code":null}', "I could not finish."])
@pytest.mark.asyncio
async def test_exhausted_blocker_retry_preserves_authoring_diagnostic(
    real_agent_config, mock_llm_create, retry_content
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    diagnostic = "The average_order_value expression does not match its derive formula."
    mock_llm_create.reset(
        responses=[
            build_simple_response(
                json.dumps({"status": "blocked", "blocker_code": "derive_expression_mismatch", "output": diagnostic})
            ),
            build_simple_response(retry_content),
        ]
    )
    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    node.tools = [tool for tool in node.tools if tool.name != "submit_semantic_delivery"]
    node.input = SemanticNodeInput(user_message="Update the average order value metric")
    node._finalize_selected_osi_artifact = MagicMock()

    actions = [action async for action in node.execute_stream(ActionHistoryManager())]

    assert _stream_call_count(mock_llm_create) == 2
    assert actions[-1].output["success"] is False
    assert diagnostic in actions[-1].output["error"]
    assert "derive_expression_mismatch" in actions[-1].output["error"]
    node._finalize_selected_osi_artifact.assert_not_called()


@pytest.mark.parametrize(
    ("payload", "expected_status", "expected_success"),
    [
        (
            {"status": "skipped", "skip_reason": "no_semantic_change", "output": "No change required"},
            "skipped",
            True,
        ),
        (
            {
                "status": "blocked",
                "blocker_code": "semantic_model_required",
                "output": "A semantic model is required",
            },
            "blocked",
            False,
        ),
        (
            {
                "status": "blocked",
                "blocker_code": "semantic_model_referenced_by_ontology",
                "output": "An ontology mapping still references the selected model.",
            },
            "blocked",
            False,
        ),
        (
            {
                "status": "blocked",
                "blocker_code": "semantic_model_inline_in_mapping",
                "output": "The model is inline in an Ossie mapping document; edit the mapping directly",
            },
            "blocked",
            False,
        ),
    ],
)
@pytest.mark.asyncio
async def test_supported_outcome_does_not_retry(
    real_agent_config,
    mock_llm_create,
    payload,
    expected_status,
    expected_success,
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    mock_llm_create.reset(
        responses=[
            MockLLMResponse(content="Trailing prose", tool_calls=[MockToolCall("submit_semantic_delivery", payload)])
        ]
    )
    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    node.input = SemanticNodeInput(user_message="Update the orders dataset")
    node._finalize_selected_osi_artifact = MagicMock(return_value="subject/semantic_models/warehouse/orders.yml")

    actions = [action async for action in node.execute_stream(ActionHistoryManager())]

    assert _stream_call_count(mock_llm_create) == 1
    assert actions[-1].output["status"] == expected_status
    assert actions[-1].output["success"] is expected_success
    assert actions[-1].output["blocker_code"] == payload.get("blocker_code")
    node._finalize_selected_osi_artifact.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("pattern", ["semantic_tools.*", "*"])
async def test_builtin_delivery_stays_local_when_other_tools_are_proxied(real_agent_config, pattern):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.tools.proxy.proxy_tool import apply_proxy_tools
    from datus.tools.proxy.tool_result_channel import ToolResultChannel

    node = SemanticModelingAgenticNode(real_agent_config)
    try:
        apply_proxy_tools(node, [pattern], channel=ToolResultChannel())
        assert "list_existing_osi_semantic_models" in node.proxied_tool_names
        assert "submit_semantic_delivery" not in node.proxied_tool_names
        submit = next(tool for tool in node.tools if tool.name == "submit_semantic_delivery")
        payload = {"status": "skipped", "skip_reason": "no_semantic_change", "output": "Already current."}
        assert (await submit.on_invoke_tool(None, json.dumps(payload)))["success"] == 1
        assert node.authoring_session.delivery_submission["output"] == payload["output"]
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_unsupported_outcome_still_fails_after_one_retry(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                content="The semantic model is complete.",
                tool_calls=[MockToolCall("submit_semantic_delivery", {"status": "generated", "output": " "})],
            ),
            build_simple_response('{"status":"generated","output":"The model is complete."}'),
        ]
    )
    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    node.input = SemanticNodeInput(user_message="Update the orders dataset")

    actions = [action async for action in node.execute_stream(ActionHistoryManager())]

    assert _stream_call_count(mock_llm_create) == 2
    assert mock_llm_create.tool_results[0]["output"]["success"] == 0
    assert actions[-1].output["success"] is False
    assert "No valid semantic delivery" in actions[-1].output["error"]


@pytest.mark.asyncio
async def test_unified_result_can_skip_when_no_semantic_change_is_needed(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    payload = {"status": "skipped", "skip_reason": "no_semantic_change", "output": "No semantic change is required."}
    mock_llm_create.reset(responses=[build_simple_response(f"```json\n{json.dumps(payload)}\n```")])
    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    node.tools = [tool for tool in node.tools if tool.name != "submit_semantic_delivery"]
    node.input = SemanticNodeInput(user_message="Explain the existing metric")
    with patch.object(semantic_authoring, "inspect_osi_semantic_model_inventory") as inventory:
        async for _ in node.execute_stream(ActionHistoryManager()):
            pass
    inventory.assert_not_called()
    result = node.result

    assert result.status == "skipped"
    assert result.skip_reason == "no_semantic_change"
    assert result.response == "No semantic change is required."


@pytest.mark.parametrize(
    ("metrics_yaml", "expected_scope", "touched_metrics"),
    [
        ("metrics: []\n", "semantic_model", []),
        (
            "metrics:\n"
            "  - name: order_count\n"
            "    expression:\n"
            "      dialects: [{dialect: STARROCKS, expression: 'COUNT(*)'}]\n",
            "all",
            ["order_count"],
        ),
    ],
)
def test_host_finalizer_validates_and_reconciles_complete_selected_yaml(
    real_agent_config,
    mock_llm_create,
    metrics_yaml,
    expected_scope,
    touched_metrics,
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.tools.func_tool.base import FuncToolResult

    model_dir = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / "orders.yml"
    target.write_text(
        "version: 0.3.0.dev0\nname: orders_model\ndatasets:\n  - name: orders\n    source: orders\n    fields: []\nrelationships: []\n"
        + metrics_yaml,
        encoding="utf-8",
    )
    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    public_path = f"subject/semantic_models/{real_agent_config.current_datasource}/orders.yml"
    node.osi_target_state.select(
        {
            "semantic_model_name": "orders_model",
            "semantic_model_file": public_path,
            "absolute_path": str(target.resolve()),
            "artifact_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        },
        mode="planned",
    )
    node.osi_target_state.artifact_snapshot_path = str(target.resolve())
    node.osi_target_state.artifact_snapshot_content = target.read_bytes()
    node.osi_target_state.touched_metric_names = list(touched_metrics)
    compiled_validation_recorded = False
    expected_compiled_catalog = {}
    if touched_metrics:
        expected_compiled_catalog = {
            "order_count": {
                "name": "order_count",
                "kind": "aggregate",
                "datasets": ["orders"],
                "measures": ["order_count"],
            }
        }
        compiled_validation_recorded = node.generation_evidence.record_compiled_validation(
            {
                "artifact_sha256": {str(target.resolve()): "sha256:" + hashlib.sha256(target.read_bytes()).hexdigest()},
                "compiled_metrics": list(expected_compiled_catalog.values()),
                "compiled_metric_digests": {"order_count": "sha256:" + hashlib.sha256(b"order_count").hexdigest()},
            },
            metric_names=touched_metrics,
        )
    assert compiled_validation_recorded is bool(touched_metrics)

    def validate_final_content(**kwargs):
        assert _record_current_compiled_evidence(node, target) == expected_compiled_catalog
        return FuncToolResult(result={"valid": True, "scope": expected_scope})

    node.semantic_tools.validate_semantic = MagicMock(side_effect=validate_final_content)

    with patch.object(
        node.generation_tools,
        "sync_osi_to_db",
        return_value={"success": True},
    ) as reconcile:
        result = node._finalize_selected_osi_artifact()

    assert result == public_path
    node.semantic_tools.validate_semantic.assert_called_once_with(
        scope=expected_scope,
        semantic_model_name="orders_model",
    )
    reconcile.assert_called_once_with(
        str(target.resolve()),
        include_semantic_objects=True,
        include_metrics=bool(touched_metrics),
        metric_names_to_sync=set(touched_metrics),
        compiled_metric_catalog=expected_compiled_catalog,
    )
    assert node.osi_target_state.artifact_snapshot_path == ""


def test_host_finalizer_reports_unavailable_semantic_validation(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    model_dir = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / "orders.yml"
    target.write_text(
        "version: 0.3.0.dev0\nname: orders_model\ndatasets: []\nmetrics: []\n",
        encoding="utf-8",
    )
    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    node.osi_target_state.select(
        {
            "semantic_model_name": "orders_model",
            "semantic_model_file": f"subject/semantic_models/{real_agent_config.current_datasource}/orders.yml",
            "absolute_path": str(target.resolve()),
            "artifact_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        },
        mode="planned",
    )
    node.semantic_tools = None

    with pytest.raises(RuntimeError, match="validate_semantic is unavailable"):
        node._finalize_selected_osi_artifact()


@pytest.mark.parametrize("authoring_scope", ["full", "datasets"])
@pytest.mark.parametrize("legacy_has_uid", [False, True])
def test_finalizer_fills_legacy_uids_and_reconciles_existing_kb_identities(
    real_agent_config, mock_llm_create, authoring_scope, legacy_has_uid
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.agent.node.stream_run_context import StreamRunContext
    from datus.tools.func_tool.base import FuncToolResult
    from datus.tools.semantic_tools.metric_identity import metric_uid

    node = SemanticModelingAgenticNode(
        agent_config=real_agent_config, execution_mode="workflow", authoring_scope=authoring_scope
    )
    model_dir = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / "uid_model.yml"
    retained_uid = "tz4a98xxat96iws9zmbrgj3a"
    metrics = [
        {
            "name": name,
            "description": name,
            "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "COUNT(*)"}]},
        }
        for name in ("legacy", "retained")
    ]
    metrics[1]["nonportable_extensions"] = [{"vendor_name": "DATUS", "data": {"uid": retained_uid}}]
    if legacy_has_uid:
        metrics[0]["nonportable_extensions"] = [{"vendor_name": "DATUS", "data": {"uid": "a" * 24}}]
    target.write_text(
        yaml.safe_dump(
            {
                "version": "0.3.0.dev0",
                "name": "uid_model",
                "datasets": [{"name": "orders", "source": "orders"}],
                "metrics": metrics,
            },
            sort_keys=False,
        )
    )
    node.osi_target_state.select(
        {
            "semantic_model_name": "uid_model",
            "semantic_model_file": str(target),
            "absolute_path": str(target.resolve()),
            "artifact_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        },
        mode="bound",
    )
    # Seed an existing KB identity so the unchanged YAML metric also needs sync.
    doc = node.generation_tools._load_osi_document(metric_file=str(target))
    rows = node.generation_tools._build_osi_metric_objects(
        doc=doc, metric_file=str(target), target_metric_names={"retained"}, compiled_metric_catalog=None
    )
    rows[0]["uid"] = "previous-kb-identity"
    node.generation_tools.metric_rag.upsert_batch(rows)
    node.osi_target_state.record_metric_touch(target, None, ["retained"])
    node.generation_evidence.record_semantic_artifact_validation("uid_model", target, validation_scope="all")

    def validate_current(**kwargs):
        current = yaml.safe_load(target.read_bytes())["metrics"]
        assert all(metric_uid(metric) for metric in current)
        assert {metric["name"] for metric in current} == set(node._semantic_validation_metric_names())
        _record_current_compiled_evidence(node, target)
        return FuncToolResult(result={"valid": True, "scope": "all"})

    node.semantic_tools.validate_semantic = MagicMock(side_effect=validate_current)
    original_content = target.read_bytes()
    ctx = StreamRunContext(
        user_input=SemanticNodeInput(user_message="Update the model"), action_history_manager=ActionHistoryManager()
    )
    submitted = node.authoring_session.submit_semantic_delivery("generated", "Ready")
    assert submitted.success == 1, submitted.error
    result = node._build_success_result(ctx)
    assert result.success is True
    assert result.status == "generated"
    current = yaml.safe_load(target.read_bytes())["metrics"]
    identities = {metric["name"]: metric_uid(metric) for metric in current}
    assert identities["retained"] == retained_uid
    assert len(identities["legacy"]) == 24
    assert (target.read_bytes() == original_content) is legacy_has_uid
    assert set(node.osi_target_state.touched_metric_names) == {"legacy", "retained"}
    kb_rows = node.generation_tools.metric_rag.list_artifact_rows(str(target))
    assert {row["name"]: row["uid"] for row in kb_rows} == identities
    node.semantic_tools.validate_semantic.assert_called_once()
    assert node.generation_evidence.compiled_validation_passed(str(target), list(identities))
    assert node.osi_target_state.artifact_snapshot_path == ""
    content = target.read_bytes()
    # Reconciling the legacy identity expands the touched scope even when the bytes stay the same.
    assert node.authoring_session.delivery_state() == {"delivery": None, "delivery_stale": True}
    assert node._finalize_selected_osi_artifact() == str(target)
    assert target.read_bytes() == content
    node.semantic_tools.validate_semantic.assert_called_once()


@pytest.mark.parametrize("second_name", ["order_count", "REVENUE"])
def test_finalizer_enforces_kb_name_uniqueness_before_uid_or_kb_writes(real_agent_config, mock_llm_create, second_name):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.tools.semantic_tools.dosi.authoring import validate_dosi_document
    from datus.tools.semantic_tools.metric_identity import metric_uid

    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    model_dir = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / "uid_name_validation.yml"
    document = {
        "version": "0.3.0.dev0",
        "name": "uid_name_validation",
        "datasets": [
            {
                "name": "orders",
                "source": "orders",
                "fields": [
                    {"name": "amount", "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "amount"}]}}
                ],
            }
        ],
        "metrics": [
            {"name": name, "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "SUM(orders.amount)"}]}}
            for name in ("revenue", second_name)
        ],
    }
    # Native Dosi accepts both names; the host also needs the KB's uniqueness rule.
    validate_dosi_document(document)
    target.write_text(yaml.safe_dump(document, sort_keys=False))
    original = target.read_bytes()
    node.osi_target_state.select(
        {
            "semantic_model_name": "uid_name_validation",
            "semantic_model_file": str(target),
            "absolute_path": str(target.resolve()),
            "artifact_sha256": hashlib.sha256(original).hexdigest(),
        },
        mode="bound",
    )
    if second_name == "REVENUE":
        with patch.object(node.generation_tools, "sync_osi_to_db") as sync:
            with pytest.raises(ValueError, match="Metric name conflict"):
                node._finalize_selected_osi_artifact()
            sync.assert_not_called()
        assert target.read_bytes() == original
        assert not node.osi_target_state.touched_metric_names
        assert not node.osi_target_state.artifact_snapshot_path
        assert not node.generation_tools.metric_rag.list_artifact_rows(str(target))
    else:
        assert node._finalize_selected_osi_artifact() == str(target)
        metrics = yaml.safe_load(target.read_bytes())["metrics"]
        identities = {metric["name"]: metric_uid(metric) for metric in metrics}
        assert len(set(identities.values())) == 2
        assert all(identities.values())
        kb_rows = node.generation_tools.metric_rag.list_artifact_rows(str(target))
        assert {row["name"]: row["uid"] for row in kb_rows} == identities


@pytest.mark.parametrize(
    ("reply", "recovery", "denied"),
    [
        ('{"status":"generated","output":"example"}', None, False),
        ('```json\n{"status":"generated","output":"example"}\n```', None, False),
        ('Here is an example: {"status":"generated","output":"example"}', None, False),
        ('{"status":"generated","output":"example","other":true}', None, False),
        ("", "The removal avoided a duplicate metric.", False),
        ("   ", "The removal avoided a duplicate metric.", False),
        ("", "The removal avoided a duplicate metric.", True),
        ("   ", '{"status":"generated","output":"example"}', True),
        ('{"status":"generated","output":"example"}', None, True),
    ],
)
@pytest.mark.asyncio
async def test_interactive_followup_preserves_reply_without_delivery(
    real_agent_config, mock_llm_create, reply, recovery, denied
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.tools.permission.permission_config import PermissionConfig

    if denied:
        real_agent_config.permissions_config = PermissionConfig.from_dict(
            {
                "default_permission": "allow",
                "rules": [{"tool": "semantic_tools", "pattern": "submit_semantic_delivery", "permission": "deny"}],
            }
        )
        real_agent_config.restrict_tool_visibility = True
    node = SemanticModelingAgenticNode(real_agent_config)
    node.input = SemanticNodeInput(user_message="Why were the original repair metrics removed?")
    responses = [build_simple_response(reply)]
    if recovery is not None:
        responses.append(build_simple_response(recovery))
    mock_llm_create.reset(responses=responses)
    node._finalize_selected_osi_artifact = MagicMock()

    actions = [action async for action in node.execute_stream(ActionHistoryManager())]

    assert ("submit_semantic_delivery" in mock_llm_create.call_history[0]["tools"]) is not denied
    assert _stream_call_count(mock_llm_create) == (2 if recovery is not None else 1)
    assert (mock_llm_create.call_history[-1]["prompt"] == "Reply to the user in natural Markdown only.") is (
        denied and recovery is not None
    )
    assert not any(action.role == "tool" for action in actions)
    assert actions[-1].output["response"] == (recovery or reply)
    assert actions[-1].output["success"] is True
    assert actions[-1].output["status"] is None
    assert actions[-1].output["semantic_models"] == []
    node._finalize_selected_osi_artifact.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change,first,recovery,expected",
    [
        (False, "Already uses closed orders.", None, "conversation"),
        (False, "", "Already uses closed orders.", "conversation"),
        (False, "   ", "Already uses closed orders.", "conversation"),
        (False, "", "   ", "empty"),
        (False, '{"status":"generated","output":"example"}', None, "conversation"),
        (True, '{"status":"generated","output":"Updated denominator."}', None, "generated"),
        (True, "Edited the denominator.", '{"status":"generated","output":"Updated denominator."}', "generated"),
        (True, "Edited the denominator.", "", "failed"),
        (
            True,
            "The old denominator was unable to account for returns.",
            '{"status":"generated","output":"Updated denominator."}',
            "generated",
        ),
        (True, '{"status":"generated","output":""}', "", "failed"),
        (True, '{"status":"generated","output":"   "}', "", "failed"),
        (True, '{"status":"skipped","skip_reason":"no_semantic_change","output":"Skipped."}', None, "failed"),
        (True, '{"status":"blocked","blocker_code":"semantic_model_required","output":"Blocked."}', None, "failed"),
        (True, "", None, "cancel"),
    ],
)
async def test_conditional_edit_delivers_or_rolls_back(
    real_agent_config, mock_llm_create, change, first, recovery, expected
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.tools.permission.profiles import get_profile
    from tests.unit_tests.mock_llm_model import MockLLMResponse, MockToolCall

    real_agent_config.permissions_config = get_profile("dangerous")
    real_agent_config.active_profile_name = "dangerous"

    model_dir = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
    model_dir.mkdir(parents=True, exist_ok=True)
    model = model_dir / "orders.yaml"
    denominator = "opened" if change else "closed"
    original = f"version: 0.3.0.dev0\nname: orders\ndescription: {denominator} orders\ndatasets:\n  - name: orders\n    source: orders\n    fields: []\n"
    model.write_text(original)
    tools = []
    if change:
        tools.append(
            MockToolCall(
                "edit_file", {"path": str(model), "old_string": "opened orders", "new_string": "closed orders"}
            )
        )
    replies = [MockLLMResponse(content=first, tool_calls=tools)]
    if recovery is not None:
        replies.append(build_simple_response(recovery))
    mock_llm_create.reset(responses=replies)
    node = SemanticModelingAgenticNode(real_agent_config)
    node.tools = [tool for tool in node.tools if tool.name != "submit_semantic_delivery"]
    node.input = SemanticNodeInput(user_message="Use closed orders for the denominator if needed.")
    node._finalize_selected_osi_artifact = MagicMock(return_value=str(model))
    stream = node.execute_stream()
    edits_before_cancellation = []
    async for action in stream:
        if expected == "cancel" and action.action_type == "edit_file" and action.action_id.startswith("complete_"):
            edits_before_cancellation.append(model.read_text())
            await stream.aclose()
            break
    assert all(entry["output"]["success"] == 1 for entry in mock_llm_create.tool_results)
    assert _stream_call_count(mock_llm_create) == (2 if recovery is not None else 1)
    assert model.read_text() == (
        original.replace("opened orders", "closed orders") if expected == "generated" else original
    )
    assert edits_before_cancellation == (
        [original.replace("opened orders", "closed orders")] if expected == "cancel" else []
    )
    assert node._finalize_selected_osi_artifact.call_count == int(expected == "generated")
    progress = json.loads(first)["output"] if first.startswith("{") else first
    if recovery == "":
        progress = "No final response was received."
    failure = f"Semantic model changes were not published. {progress}"
    expected_result = {
        "cancel": None,
        "empty": (False, None, "", "semantic_modeling must return a supported status."),
        "failed": (False, None, failure, failure),
        "generated": (True, "generated", "Updated denominator.", None),
        "conversation": (True, None, recovery or first, None),
    }[expected]
    result = node.result
    actual = (result.success, result.status, result.response, result.error) if result is not None else None
    assert actual == expected_result


@pytest.mark.asyncio
async def test_nov17_followup_reads_original_metrics_without_redelivering(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from tests.unit_tests.mock_llm_model import MockLLMResponse, MockToolCall

    names = [f"repair_{i}" for i in range(19)] + [f"service_{i}" for i in range(23)]
    model = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource) / "orders.yml"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text(
        yaml.safe_dump(
            {
                "version": "0.3.0.dev0",
                "name": "orders",
                "datasets": [
                    {
                        "name": "schools",
                        "source": "main.schools",
                        "primary_key": ["CDSCode"],
                        "fields": [
                            {
                                "name": "CDSCode",
                                "expression": {"sql": "CDSCode"},
                            }
                        ],
                    }
                ],
                "metrics": [
                    {
                        "name": name,
                        "expression": {"sql": "COUNT(schools.CDSCode)"},
                        "nonportable_extensions": [
                            {"vendor_name": "DATUS", "data": {"v": "1.4", "dataset": "schools"}}
                        ],
                    }
                    for name in names
                ],
            }
        )
    )
    original = model.read_bytes()
    node = SemanticModelingAgenticNode(real_agent_config)
    session = node._get_or_create_session()
    await session.add_items(
        [
            {"role": "user", "content": "Add 23 service-order metrics."},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": '{"status":"generated","output":"Added and validated 23 service metrics."}',
                    }
                ],
            },
        ]
    )
    node.input = SemanticNodeInput(user_message="Why did you delete the original repair metrics?")
    reply = "All 19 original repair metrics are still in the file. I queried 4 of them."
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                content=reply,
                tool_calls=[
                    MockToolCall("read_file", {"path": str(model)}),
                    MockToolCall("query_metrics", {"metrics": names[:4]}),
                ],
            )
        ]
    )
    node._finalize_selected_osi_artifact = MagicMock()
    actions = [action async for action in node.execute_stream()]

    assert [entry["tool"] for entry in mock_llm_create.tool_results] == ["read_file", "query_metrics"]
    for entry in mock_llm_create.tool_results:
        assert entry["output"]["success"] == 1, entry["output"]
    assert _stream_call_count(mock_llm_create) == 1
    assert model.read_bytes() == original
    assert actions[-1].output["success"] and actions[-1].output["status"] is None
    assert actions[-1].output["response"] == reply
    node._finalize_selected_osi_artifact.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["tool", "retry_notification"])
@pytest.mark.parametrize("split_json", [False, True], ids=["example", "split-json-string"])
async def test_multipart_terminal_reply_preserves_provider_text(
    real_agent_config, mock_llm_create, monkeypatch, boundary, split_json
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus

    if split_json:
        first, second = '{"status":"skipped","skip_reason":"no_semantic_change","output":"Already ', 'present."}'
        expected = ("skipped", "Already present.")
    else:
        first, second = (
            "For example, a completed delivery looks like this.\n",
            '{"status":"generated","output":"Updated orders"}',
        )
        expected = (None, first + second)

    async def stream(**kwargs):
        for role, kind, content in [
            (ActionRole.ASSISTANT, "response", "Checking the current model."),
            (ActionRole.TOOL if boundary == "tool" else ActionRole.ASSISTANT, boundary, ""),
            (ActionRole.ASSISTANT, "response", first),
            (ActionRole.ASSISTANT, "response", second),
        ]:
            yield ActionHistory.create_action(
                role=role,
                action_type=kind,
                messages=content,
                input_data={},
                output_data={"raw_output": content, "is_thinking": False},
                status=ActionStatus.SUCCESS,
            )

    monkeypatch.setattr(mock_llm_create, "generate_with_tools_stream", stream)
    node = SemanticModelingAgenticNode(real_agent_config)
    node.tools = [tool for tool in node.tools if tool.name != "submit_semantic_delivery"]
    node.input = SemanticNodeInput(user_message="Show me an example of the delivery format.")
    actions = [action async for action in node.execute_stream()]
    result = actions[-1].output
    assert result["success"] is True
    assert (result["status"], result["response"]) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("submitted", [False, True])
@pytest.mark.parametrize("configurable", [False, True])
async def test_truncated_provider_only_suppresses_provider_text(
    real_agent_config, mock_llm_create, monkeypatch, submitted, configurable
):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.api.services.chat_task_manager import _collect_answer

    payload = {"status": "skipped", "output": "Already current.", "skip_reason": "no_semantic_change"}
    calls = [MockToolCall("submit_semantic_delivery", payload)] if submitted else []
    mock_llm_create.reset(responses=[MockLLMResponse(content="Turn limit reached", tool_calls=calls)])
    original = mock_llm_create.generate_with_tools_stream

    async def stream(**kwargs):
        async for action in original(**kwargs):
            if action.action_type == "response":
                action.output["incomplete"] = True
            yield action

    monkeypatch.setattr(mock_llm_create, "generate_with_tools_stream", stream)
    if configurable:
        from datus.agent.node.node_factory import create_interactive_node, create_node_input

        real_agent_config.agentic_nodes["research"] = {
            "node_class": "configurable",
            "instructions": "Check the current semantic model.",
            "tools": ["list_existing_osi_semantic_models", "submit_semantic_delivery"],
            "scoped_context": {
                "datasource": real_agent_config.current_datasource,
                "project_files": ["subject/semantic_models/**"],
            },
        }
        node = create_interactive_node("research", real_agent_config)
        node.input = create_node_input("Check the model.", node)
    else:
        node = SemanticModelingAgenticNode(real_agent_config)
        node.input = SemanticNodeInput(user_message="Check the model.")
    blocks = {}
    try:
        async for action in node.execute_stream():
            _collect_answer(blocks, action)
        assert list(blocks.values()) == ([payload["output"]] if submitted else [])
    finally:
        if configurable:
            await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_review", [None, "accepted", "changes_requested"])
async def test_parent_chat_completes_after_delegated_plan_review_cancellation(
    real_agent_config, mock_llm_create, prior_review
):
    from datus.agent.node.node_factory import create_interactive_node, create_node_input
    from datus.api.services.action_sse_converter import action_to_sse_event
    from datus.schemas.action_history import TOOL_PREVIEW_ACTION_TYPE
    from datus.tools.func_tool.semantic_plan_file_tools import SEMANTIC_PLAN_CANCELLED, SEMANTIC_PLAN_CANCELLED_OUTCOME
    from datus.tools.permission.profiles import get_profile
    from datus.tools.proxy.semantic_plan_review import apply_semantic_plan_review
    from datus.tools.proxy.tool_result_channel import ToolResultChannel

    config = real_agent_config
    config.agentic_nodes["chat"].update(tools="sub_agent_tools.task", subagents="semantic_modeling")
    config.permissions_config = get_profile("dangerous")
    config.active_profile_name = "dangerous"
    model_dir = config.path_manager.semantic_model_path(config.current_datasource)
    model_dir.mkdir(parents=True, exist_ok=True)
    model = model_dir / "orders.yaml"
    original = """version: 0.3.0.dev0
name: orders
description: Open orders
datasets:
  - name: orders
    source: main.schools
    fields:
      - name: CDSCode
        expression:
          dialects: [{dialect: ANSI_SQL, expression: CDSCode}]
"""
    model.write_text(original)
    edit = MockToolCall("edit_file", {"path": str(model), "old_string": "Open orders", "new_string": "Closed orders"})
    planned = MockToolCall(
        "write_semantic_model_plan_file", {"model_name": "orders", "plan_json": {"summary": "Orders"}}
    )
    earlier = MockToolCall(
        "write_semantic_model_plan_file", {"model_name": "orders", "plan_json": {"summary": "Initial orders"}}
    )
    delivery = MockToolCall("submit_semantic_delivery", {"status": "generated", "output": "Changed orders"})
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                content="I can still help with orders.",
                tool_calls=[MockToolCall("task", {"type": "semantic_modeling", "prompt": "Model orders"})],
            ),
            MockLLMResponse(
                content="",
                tool_calls=[
                    edit,
                    delivery,
                    *([earlier] if prior_review else []),
                    planned,
                    edit,
                    MockToolCall("delete_osi_datasets", {"path": str(model), "dataset_names": ["orders"]}),
                    delivery,
                    planned,
                ],
            ),
        ]
    )
    parent = create_interactive_node(None, config, execution_mode="interactive")
    parent.input = create_node_input("Model orders", parent)
    parent.tool_channel = ToolResultChannel()
    apply_semantic_plan_review(parent)
    review_ids = []
    actions = []
    reported = []
    try:
        async for action in parent.execute_stream_with_interactions():
            actions.append(action)
            if action.action_type == TOOL_PREVIEW_ACTION_TYPE:
                status = prior_review if prior_review and not review_ids else "cancelled"
                review = {"review_status": status}
                if status == "changes_requested":
                    review["feedback"] = "Include closed orders"
                review_ids.append(action.action_id)
                reported.append(
                    await parent.tool_channel.publish(
                        action.action_id, {"success": int(status == "accepted"), "result": review}
                    )
                )
    finally:
        await parent.aclose()

    assert len(review_ids) == (2 if prior_review else 1), mock_llm_create.tool_results
    assert reported == [True] * len(review_ids)
    completions = [action for action in actions if action.action_id == f"complete_{review_ids[-1]}"]
    assert len(completions) == 1
    event = action_to_sse_event(completions[0], 1, completions[0].action_id)
    card = event.data.payload.content[0].payload
    assert card["callToolId"] == review_ids[-1]
    assert card["result"]["success"] == 1
    assert card["result"]["result"]["review_status"] == "cancelled"

    outcomes = {
        name: [entry["output"] for entry in mock_llm_create.tool_results if entry["tool"] == name]
        for name in (
            "edit_file",
            "delete_osi_datasets",
            "submit_semantic_delivery",
            "write_semantic_model_plan_file",
            "task",
        )
    }
    for name in ("edit_file", "submit_semantic_delivery"):
        assert [result["success"] for result in outcomes[name]] == [1, 0]
        assert SEMANTIC_PLAN_CANCELLED in outcomes[name][1]["error"]
    assert SEMANTIC_PLAN_CANCELLED in outcomes["delete_osi_datasets"][0]["error"]
    plans = outcomes["write_semantic_model_plan_file"]
    assert SEMANTIC_PLAN_CANCELLED in plans[-1]["error"]
    if prior_review is None:
        assert len(plans) == 2
    else:
        prior = plans[0]["result"]
        assert prior["review_status"] == prior_review
        if prior_review == "accepted":
            saved = Path(config.project_root) / prior["path"]
            assert json.loads(saved.read_text())["plan"]["summary"] == "Initial orders"
        else:
            assert prior["feedback"] == "Include closed orders"
    assert outcomes["task"][0]["success"] == 1, outcomes["task"]
    response = outcomes["task"][0]["result"]["response"]
    assert response == SEMANTIC_PLAN_CANCELLED_OUTCOME
    assert response == (
        "The user cancelled this proposed revision. It was not saved or approved for implementation. "
        "Authoring is closed for this turn. No further verification, feedback lookup, or re-delegation "
        "is needed for this proposal."
    )
    assert parent.result.success is True
    assert "I can still help with orders." in parent.result.response
    assert model.read_text() == original


@pytest.mark.parametrize("source", ["snapshot", "cleanup_error"])
def test_cancelled_modeling_reports_cleanup_failure(real_agent_config, mock_llm_create, source):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.agent.node.stream_run_context import StreamRunContext

    node = SemanticModelingAgenticNode(real_agent_config)
    writer = node.semantic_plan_file_tool
    writer.cancel_turn()
    if source == "snapshot":
        node.osi_target_state.artifact_snapshot_path = "orders.yml"
        expected = "Could not restore the semantic model snapshot"
    else:
        expected = "Cleanup could not finish"
        writer.record_cancel_error(expected)

    ctx = StreamRunContext(SemanticNodeInput(user_message="Cancel the plan"), ActionHistoryManager())
    result = node._build_success_result(ctx)
    assert result.success is False
    assert expected in result.error
    assert result.response == result.error


@pytest.mark.asyncio
async def test_modeling_retries_unrestored_snapshot_before_reset(real_agent_config, mock_llm_create, monkeypatch):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.agent.node.stream_run_context import StreamRunContext
    from datus.tools.func_tool import semantic_model_workspace
    from tests.unit_tests.semantic_plan_support import select_plan_model

    node = SemanticModelingAgenticNode(real_agent_config)
    target = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource) / "orders.yml"
    target.parent.mkdir(parents=True, exist_ok=True)
    original = b"name: orders\ndescription: Original orders\n"
    edited = b"name: orders\ndescription: Edited orders\n"
    target.write_bytes(edited)
    state = node.osi_target_state
    select_plan_model(state, target, "orders")
    state.record_artifact_snapshot(target, original)
    node.semantic_plan_file_tool.cancel_turn()
    node.input = SemanticNodeInput(user_message="Start the next modeling turn")
    ctx = StreamRunContext(node.input, ActionHistoryManager())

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
async def test_modeling_releases_reconciled_checkpoint_before_next_turn(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.agent.node.stream_run_context import StreamRunContext
    from tests.unit_tests.semantic_plan_support import select_plan_model

    node = SemanticModelingAgenticNode(real_agent_config)
    target = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource) / "orders.yml"
    target.parent.mkdir(parents=True, exist_ok=True)
    original = b"name: orders\ndescription: Original orders\n"
    reconciled = b"name: orders\ndescription: Reconciled orders\n"
    target.write_bytes(reconciled)
    state = node.osi_target_state
    select_plan_model(state, target, "orders")
    state.record_artifact_snapshot(target, original)
    node.authoring_session._reconciled_sha256 = state.artifact_sha256
    node.input = SemanticNodeInput(user_message="Start the next modeling turn")

    try:
        await node._before_stream(StreamRunContext(node.input, ActionHistoryManager()))
        assert target.read_bytes() == reconciled
        assert not state.artifact_snapshot_path
        assert state.artifact_snapshot_content is None
        assert not node.authoring_session._reconciled_sha256
    finally:
        await node.aclose()


async def _stop_modeling(real_agent_config, mock_llm_create, monkeypatch, stop):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.tools.permission.profiles import get_profile
    from datus.utils.exceptions import DatusException, ErrorCode

    real_agent_config.permissions_config = get_profile("dangerous")
    real_agent_config.active_profile_name = "dangerous"
    node = SemanticModelingAgenticNode(real_agent_config)
    node.input = SemanticNodeInput(user_message="Update order totals.", max_turns=3)
    folder = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / "orders.yml"
    public = target.relative_to(real_agent_config.project_root).as_posix()
    original = "version: 0.3.0.dev0\nname: orders\ndatasets: [{name: orders, source: orders}]\n"
    target.write_text(original)
    tool = MockToolCall(
        "upsert_osi_metrics",
        {"path": public, "dataset": "orders", "metrics_json": [{"name": "total", "expression": {"sql": "COUNT(*)"}}]},
    )
    calls = [tool]
    if stop == "delete":
        calls = [MockToolCall("delete_osi_semantic_model", {"path": public})]
    if stop == "submitted":
        calls.append(MockToolCall("submit_semantic_delivery", {"status": "generated", "output": "Delivered."}))
        node._finalize_selected_osi_artifact = MagicMock(return_value=public)
    if stop == "persistence":
        monkeypatch.setattr(
            "datus.agent.semantic_checkpoint.atomic_write_bytes", MagicMock(side_effect=OSError("disk full"))
        )
    if stop == "rollback":
        monkeypatch.setattr(node.semantic_model_workspace, "rollback_failed_authoring", lambda: False)
    mock_llm_create.reset(responses=[MockLLMResponse(content="Work in progress", tool_calls=calls)])
    original_stream = mock_llm_create.generate_with_tools_stream
    turns = []

    async def stream(**kwargs):
        turns.append(kwargs["max_turns"])
        async for action in original_stream(**kwargs):
            if stop == "claude" and action.action_type == "response":
                action.output.update(stop_reason="max_turns", incomplete=True)
            yield action
        if stop != "claude":
            raise DatusException(ErrorCode.MODEL_MAX_TURNS_EXCEEDED, message_args={"max_turns": 3})

    monkeypatch.setattr(mock_llm_create, "generate_with_tools_stream", stream)
    actions = [action async for action in node.execute_stream()]
    assert turns == [3]
    assert all(item["output"]["success"] for item in mock_llm_create.tool_results), mock_llm_create.tool_results
    monkeypatch.setattr(mock_llm_create, "generate_with_tools_stream", original_stream)
    return node, actions[-1], target, original, public


@pytest.mark.asyncio
async def test_turn_limit_respects_current_submission(real_agent_config, mock_llm_create, monkeypatch):
    node, _, target, _, _ = await _stop_modeling(real_agent_config, mock_llm_create, monkeypatch, "submitted")
    assert node.result.success and node.result.response == "Delivered."
    assert yaml.safe_load(target.read_text())["datasets"][0]["metrics"][0]["name"] == "total"


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["delete", "persistence"])
async def test_turn_limit_without_checkpoint_rolls_back(real_agent_config, mock_llm_create, monkeypatch, stop):
    node, _, target, original, _ = await _stop_modeling(real_agent_config, mock_llm_create, monkeypatch, stop)
    assert target.read_text() == original
    assert not node.result.success and not node.result.resumable
    assert not node.checkpoints.notice()
    assert "draft saved" not in node.result.error


@pytest.mark.asyncio
async def test_turn_limit_reports_uncertain_rollback(real_agent_config, mock_llm_create, monkeypatch):
    node, _, target, original, _ = await _stop_modeling(real_agent_config, mock_llm_create, monkeypatch, "rollback")
    assert "could not be verified" in node.result.error and node.result.resumable
    assert target.read_text() != original
    assert "orders.yml" in node.checkpoints.notice()


@pytest.mark.asyncio
async def test_turn_limit_refuses_concurrent_change(real_agent_config, mock_llm_create, monkeypatch):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    node, _, target, original, public = await _stop_modeling(real_agent_config, mock_llm_create, monkeypatch, "claude")
    (checkpoint,) = node.checkpoints.directory.glob("*.json")
    stored = checkpoint.read_bytes()
    resumed = SemanticModelingAgenticNode(real_agent_config, session_id=node.session_id)
    resumed.input = SemanticNodeInput(user_message="Continue")
    await resumed._before_stream(MagicMock())
    target.write_text(original + "# concurrent\n")
    failed = resumed.bind_osi_semantic_model_target(public)
    assert not failed.success and "changed" in failed.error
    assert target.read_text().endswith("# concurrent\n") and checkpoint.read_bytes() == stored


@pytest.mark.asyncio
async def test_turn_limit_lazy_recovery(real_agent_config, mock_llm_create, monkeypatch):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.api.services.chat_task_manager import _is_turn_error_action, _turn_error_message
    from datus.tools.func_tool.sub_agent_task_tool import SubAgentTaskTool

    node, terminal, target, original, public = await _stop_modeling(
        real_agent_config, mock_llm_create, monkeypatch, "exception"
    )
    assert _is_turn_error_action(terminal)
    message = _turn_error_message(terminal)
    assert node.result.error == message
    assert str(real_agent_config.project_root) not in message
    assert node.result.resumable and public in message
    converted = SubAgentTaskTool._convert_to_func_result(
        object(), terminal.output, session_id=node.session_id, subagent_type="semantic_modeling", configurable=False
    )
    assert converted.result["session_id"] == node.session_id and converted.result["resumable"]
    (checkpoint,) = node.checkpoints.directory.glob("*.json")
    assert not node.filesystem_func_tool.read_file(str(checkpoint)).success
    stored = checkpoint.read_bytes()
    resumed = SemanticModelingAgenticNode(real_agent_config, session_id=node.session_id)
    resumed.input = SemanticNodeInput(user_message="Explain the current model.")
    mock_llm_create.reset(responses=[build_simple_response("The model has one dataset.")])
    async for _ in resumed.execute_stream():
        pass
    assert resumed.result.success and resumed.result.response == "The model has one dataset."
    assert public in resumed._build_enhanced_message(resumed.input)
    assert target.read_text() == original and checkpoint.read_bytes() == stored
    resumed.authoring_session.begin_turn()
    bound = resumed.bind_osi_semantic_model_target(public)
    assert bound.success == 1, bound.error
    assert resumed.osi_target_state.touched_metric_names == ["orders.total"]
    assert resumed.osi_target_state.artifact_snapshot_content == original.encode()
    assert not resumed.generation_evidence.validation_passed
    assert not resumed.authoring_session.delivery_submission
    assert yaml.safe_load(target.read_text())["datasets"][0]["metrics"][0]["name"] == "total"
    assert resumed.authoring_session.rollback()
    assert checkpoint.read_bytes() == stored and target.read_text() == original


@pytest.mark.asyncio
async def test_turn_limit_planned_model_collision_second_exhaustion_and_delivery(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.agent.node.stream_run_context import StreamRunContext
    from datus.tools.permission.permission_config import PermissionConfig

    real_agent_config.permissions_config = PermissionConfig.from_dict({"default_permission": "allow"})
    real_agent_config.agentic_nodes[SemanticModelingAgenticNode.NODE_NAME].pop("max_turns", None)
    node = SemanticModelingAgenticNode(real_agent_config)
    assert node.max_turns == 300
    node.input = SemanticNodeInput(user_message="Build a shop model.")
    ctx = StreamRunContext(node.input, ActionHistoryManager())
    await node._before_stream(ctx)
    target = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource) / "shop.yml"
    public = target.relative_to(real_agent_config.project_root).as_posix()
    editor = node.semantic_model_editing_tools
    created = editor.upsert_osi_datasets(public, [{"name": "orders", "source": "orders"}], create_model_name="shop")
    assert created.success == 1, created.error
    first = target.read_bytes()
    assert node.checkpoints.interrupt()[1]
    assert not target.exists()
    assert not editor.upsert_osi_datasets(public, [{"name": "returns", "source": "returns"}]).success
    await node._before_stream(ctx)
    target.write_bytes(first)
    assert not node.bind_osi_semantic_model_target(public).success
    assert target.read_bytes() == first
    target.unlink()
    assert node.authoring_session._target_precondition("validate_semantic", semantic_model_file=public) is None
    assert target.read_bytes() == first
    assert node.osi_target_state.mode == "planned"
    assert node.osi_target_state.planned_dataset_names == ["orders"]
    assert node.osi_target_state.touched_dataset_names == []
    edited = editor.upsert_osi_datasets(public, [{"name": "returns", "source": "returns"}])
    assert edited.success == 1, edited.error
    second = target.read_bytes()
    assert second != first and node.checkpoints.interrupt()[1]
    assert not target.exists()
    await node._before_stream(ctx)
    assert node.bind_osi_semantic_model_target(semantic_model_name="shop").success == 1
    assert target.read_bytes() == second
    assert node.osi_target_state.planned_dataset_names == ["orders", "returns"]
    assert node.authoring_session.submit_semantic_delivery(status="generated", output="Ready.").success == 1
    node._finalize_selected_osi_artifact = MagicMock(return_value=public)
    assert node._build_success_result(ctx).success is True
    assert not node.checkpoints.notice()


@pytest.mark.asyncio
async def test_resume_new_model_with_repeated_create_name_and_deliver(real_agent_config, mock_llm_create):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
    from datus.agent.node.stream_run_context import StreamRunContext

    node = SemanticModelingAgenticNode(real_agent_config)
    node.input = SemanticNodeInput(user_message="Build a shop model.")
    ctx = StreamRunContext(node.input, ActionHistoryManager())
    target = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource) / "shop.yml"
    public = target.relative_to(real_agent_config.project_root).as_posix()

    def upsert(dataset, name="shop"):
        return node.semantic_model_editing_tools.upsert_osi_datasets(
            public, [{"name": dataset, "source": dataset}], create_model_name=name
        )

    await node._before_stream(ctx)
    assert upsert("orders").success == 1
    assert upsert("other").success == 0
    assert node.checkpoints.interrupt()[1] is True
    assert not target.exists()

    await node._before_stream(ctx)
    resumed = upsert("returns")
    assert resumed.success == 1, resumed.error
    assert resumed.result["created"] == ["returns"]
    assert upsert("returns").result["unchanged"] == ["returns"]
    assert upsert("other", name="wrong").success == 0
    assert node.osi_target_state.planned_dataset_names == ["orders", "returns"]
    assert node.authoring_session.submit_semantic_delivery("generated", "Ready.").success == 1
    result = node._build_success_result(ctx)
    assert result.success is True and result.status == "generated"
    delivered = target.read_bytes()
    assert [item["name"] for item in yaml.safe_load(delivered)["datasets"]] == ["orders", "returns"]
    assert not node.checkpoints.directory.parent.exists()

    await node._before_stream(ctx)
    assert upsert("other").success == 0
    assert target.read_bytes() == delivered


@pytest.mark.asyncio
async def test_turn_limit_switch_corruption_and_plan_cancel(real_agent_config, mock_llm_create, monkeypatch):
    node, _, target, original, public = await _stop_modeling(
        real_agent_config, mock_llm_create, monkeypatch, "exception"
    )
    (checkpoint,) = node.checkpoints.directory.glob("*.json")
    stored = checkpoint.read_bytes()
    other = target.with_name("returns.yml")
    other.write_text(original.replace("orders", "returns"))
    await node._before_stream(MagicMock())
    assert node.bind_osi_semantic_model_target("returns.yml").success == 1
    assert target.read_text() == original and checkpoint.read_bytes() == stored
    await node._before_stream(MagicMock())
    checkpoint.write_bytes(stored.replace(b"COUNT", b"WRONG"))
    assert checkpoint.read_bytes() != stored
    assert not node.bind_osi_semantic_model_target(public).success
    assert target.read_text() == original
    checkpoint.write_bytes(stored)
    assert node.bind_osi_semantic_model_target(public).success == 1
    node.semantic_plan_file_tool.cancel_turn()
    await node.cancel_semantic_authoring()
    assert not checkpoint.exists()
    assert not node.checkpoints.directory.parent.exists()
    assert target.read_text() == original


@pytest.mark.asyncio
async def test_resume_does_not_block_deletion_recheck_and_drains_before_exhaustion(
    real_agent_config, mock_llm_create, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from datus.storage.semantic_model.artifact_file import semantic_artifact_lock

    node, _, target, original, public = await _stop_modeling(
        real_agent_config, mock_llm_create, monkeypatch, "exception"
    )
    await node._before_stream(MagicMock())
    waiting = Event()
    session = node.authoring_session

    workspace = session.semantic_model_workspace
    identity_lock = workspace.identity_mutation_lock

    def observed_lock(*args, **kwargs):
        waiting.set()
        return identity_lock(*args, **kwargs)

    monkeypatch.setattr(workspace, "identity_mutation_lock", observed_lock)
    with ThreadPoolExecutor(max_workers=2) as pool:
        with identity_lock(target), semantic_artifact_lock(target, load_before_lock=False):
            resume = pool.submit(node.bind_osi_semantic_model_target, public)
            assert waiting.wait(5)
            # A deletion inside the file lock must still be able to recheck the selected target.
            selection = session.osi_target_tools.selection_lock
            assert selection.acquire(timeout=2)
            selection.release()
            interrupt = pool.submit(node.checkpoints.interrupt)
            with session._turn_condition:
                assert session._turn_condition.wait_for(lambda: session._turn_closed, timeout=2)
            assert not interrupt.done()
        assert resume.result(timeout=5).success == 0
        assert interrupt.result(timeout=5)[1] is False
    assert target.read_text() == original
    assert public in node.checkpoints.notice()


@pytest.mark.asyncio
async def test_resume_rechecks_scope_and_writability_before_editing(real_agent_config, mock_llm_create, monkeypatch):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    node, _, target, original, public = await _stop_modeling(
        real_agent_config, mock_llm_create, monkeypatch, "exception"
    )
    restricted = SemanticModelingAgenticNode(real_agent_config, session_id=node.session_id, authoring_scope="datasets")
    restricted.input = SemanticNodeInput(user_message="Update tables", authoring_scope="datasets")
    await restricted._before_stream(MagicMock())
    assert restricted.checkpoints.notice() == ""
    await node._before_stream(MagicMock())
    editor = node.semantic_model_editing_tools
    metric = {"name": "second", "expression": {"sql": "COUNT(*)"}}
    with monkeypatch.context() as policy:
        policy.setattr(node.semantic_model_workspace, "path_allowed", lambda path: False)
        rejected = editor.upsert_osi_metrics(public, [metric], dataset="orders")
        assert rejected.success == 0 and "writable" in rejected.error
    assert target.read_text() == original
    assert public in node.checkpoints.notice()
    result = editor.upsert_osi_metrics(public, [metric], dataset="orders")
    assert result.success == 1, result.error
    assert node.osi_target_state.touched_metric_names == ["orders.total", "orders.second"]
    assert [m["name"] for m in yaml.safe_load(target.read_text())["datasets"][0]["metrics"]] == ["total", "second"]
    assert node.authoring_session.rollback()
    assert target.read_text() == original
    assert public in node.checkpoints.notice()


@pytest.mark.asyncio
@pytest.mark.parametrize("edit_tool,level", [("upsert_osi_datasets", "deny"), ("upsert_osi_metrics", "ask")])
@pytest.mark.parametrize("switch_mid_turn", [False, True])
async def test_validation_resume_requires_unconditional_edit_access(
    real_agent_config, mock_llm_create, monkeypatch, edit_tool, level, switch_mid_turn
):
    from datus.tools.permission.permission_config import PermissionConfig, PermissionLevel
    from datus.tools.permission.permission_manager import PermissionManager

    node, _, target, original, public = await _stop_modeling(
        real_agent_config, mock_llm_create, monkeypatch, "exception"
    )
    (checkpoint,) = node.checkpoints.directory.glob("*.json")
    saved = checkpoint.read_bytes()
    restricted = PermissionManager(
        PermissionConfig.from_dict(
            {
                "default_permission": "allow",
                "rules": [{"tool": "semantic_tools", "pattern": edit_tool, "permission": level}],
            }
        )
    )
    if not switch_mid_turn:
        node.permission_manager = restricted
    await node._before_stream(MagicMock())
    assert node._can_auto_restore_draft() is switch_mid_turn
    node.permission_manager = restricted
    check = node.permission_manager.check_permission
    assert check("semantic_tools", "validate", node.get_node_name()) == PermissionLevel.ALLOW
    assert check("semantic_tools", edit_tool, node.get_node_name()) == PermissionLevel(level)
    result = node.semantic_tools.validate_semantic(scope="semantic_model", semantic_model_file=public)
    assert result.success == 1, result.error
    assert target.read_bytes() == original.encode()
    assert target.read_bytes() == original.encode()
    assert checkpoint.read_bytes() == saved


def _validated_shop(real_agent_config, *, derived=False):
    from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode

    node = SemanticModelingAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
    directory = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "shop.yml"
    model = yaml.safe_load((Path(__file__).parents[3] / "data/semantic_models/derived_shop/model.yaml").read_bytes())
    model["metrics"] = []
    if not derived:
        model["datasets"] = model["datasets"][:1]
    target.write_text(yaml.safe_dump(model, sort_keys=False))
    relative = f"subject/semantic_models/{real_agent_config.current_datasource}/shop.yml"
    state = node.osi_target_state
    state.select(
        {
            "semantic_model_name": "shop",
            "semantic_model_file": relative,
            "absolute_path": str(target.resolve()),
            "artifact_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        },
        mode="bound",
    )
    state.record_metric_touch(target, None, ["orders.revenue"])
    result = node.semantic_tools.validate_semantic(scope="all", semantic_model_name="shop")
    assert result.success == 1, result.error
    assert node.generation_evidence.compiled_validation_passed(target, ["orders.revenue"])
    return node, target, relative, model


def test_delivery_rejects_an_external_change_after_validation(real_agent_config, mock_llm_create):
    node, target, _, _ = _validated_shop(real_agent_config)
    target.write_bytes(target.read_bytes() + b"# changed after validation\n")
    assert not node.generation_evidence.compiled_validation_passed(target, ["orders.revenue"])
    with pytest.raises(RuntimeError, match="changed after selection"):
        node.authoring_session.finalize()
    assert node.generation_tools.metric_rag.list_artifact_rows(str(target)) == []


@pytest.mark.parametrize("derived", [False, True])
def test_delivery_binds_native_validation_to_final_declared_metrics(real_agent_config, mock_llm_create, derived):
    from datus.tools.semantic_tools.metric_identity import metric_uid

    node, target, relative, model = _validated_shop(real_agent_config, derived=derived)
    session = node.authoring_session
    before = target.read_bytes()
    submitted = session.submit_semantic_delivery("generated", "Ready")
    assert submitted.success == 1, submitted.error
    assert session.finalize() == relative
    assert target.read_bytes() != before
    assert node.generation_evidence.compiled_validation_passed(target, ["orders.revenue"])
    datasets = yaml.safe_load(target.read_bytes())["datasets"]
    uid = metric_uid(datasets[0]["metrics"][0])
    assert len(uid) == 24
    rows = node.generation_tools.metric_rag.list_artifact_rows(str(target))
    assert [(row["name"], row["uid"]) for row in rows] == [("orders.revenue", uid)]
    assert datasets[1:] == model["datasets"][1:]


@pytest.mark.asyncio
async def test_public_validate_path_restores_checkpoint(real_agent_config, mock_llm_create, monkeypatch):
    node, _, target, original, public = await _stop_modeling(
        real_agent_config, mock_llm_create, monkeypatch, "exception"
    )
    assert target.read_text() == original
    await node._before_stream(MagicMock())
    validate = next(tool for tool in node.tools if tool.name == "validate")
    result = await validate.on_invoke_tool(None, json.dumps({"path": public}))
    assert result["success"] == 1, result
    assert node.osi_target_state.touched_metric_names == ["orders.total"]
    assert yaml.safe_load(target.read_text())["datasets"][0]["metrics"][0]["name"] == "total"
    assert node.authoring_session.rollback()
    assert target.read_text() == original
