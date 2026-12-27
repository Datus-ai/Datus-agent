# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Run a dependency-free plugin against the actual host, Dosi, SQLite and KB."""

import hashlib
import json
from contextlib import contextmanager
from json import JSONDecodeError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from datus.agent import semantic_authoring_session
from datus.agent.node.configurable_agentic_node import ConfigurableAgenticNode
from datus.agent.node.node_factory import create_interactive_node, create_node_input
from datus.agent.node.semantic_modeling_agentic_node import SemanticModelingAgenticNode
from datus.agent.semantic_authoring_session import SemanticAuthoringSession
from datus.storage.metric.store import MetricRAG
from datus.storage.semantic_model.artifact_file import model_lock_held, semantic_artifact_lock
from datus.tools.permission.profiles import get_profile
from datus.tools.registry.capabilities import TOOL_CAPABILITIES
from datus.tools.registry.dosi_catalog import dosi_tool_names
from datus.tools.semantic_tools.metric_identity import metric_uid
from datus.utils.exceptions import DatusException
from tests.unit_tests.mock_llm_model import MockLLMResponse, MockToolCall
from tests.unit_tests.plugins.conftest import plugin_env as plugin_env

_RUNTIME = """
class Runtime:
    def __init__(self, config, host):
        self.host, self.config = host, config

    async def call(self, name, arguments):
        result = await self.host.call_tool("semantic_tools." + name, arguments)
        if not result["success"]:
            raise ValueError(result["error"])
        return result["result"]

    async def prepare_turn(self, context):
        selected = await self.call("plan_osi_semantic_model_target", {"semantic_model_name": "school_model"})
        path = selected["semantic_model_file"]
        await self.call("upsert_osi_datasets", {"path": path, "create_model_name": "school_model", "datasets_json": [{
            "name": "schools", "source": "main.schools", "description": self.config.get("description", "Schools"),
            "fields": [{"name": "CDSCode", "expression": {"sql": "CDSCode"}}]
        }]})
        await self.call("upsert_osi_metrics", {"path": path, "metrics_json": [{
            "name": "school_count", "expression": {"sql": "COUNT(*)"},
            "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"v": "1.4", "dataset": "schools", "subject_path": ["schools"]}}]
        }]})
        return {"context": {"selected": path}}

    async def finalize(self, result, context):
        delivery = (await self.host.semantic_authoring.state())["delivery"]
        if self.config.get("premature_complete"):
            await self.host.semantic_authoring.complete()
        await self.host.semantic_authoring.prepare()
        await self.host.semantic_authoring.validate()
        snapshot = await self.host.semantic_authoring.reconcile()
        if self.config.get("mutate_after_reconcile"):
            await self.call("upsert_osi_datasets", {"path": snapshot["semantic_model_file"], "datasets_json": [{
                "name": "schools", "source": "main.schools", "description": "Late mutation", "fields": []
            }]})
        if not self.config.get("omit_complete"):
            snapshot = await self.host.semantic_authoring.complete()
        return {"semantic_models": [snapshot["semantic_model_file"]], "status": "generated", "snapshot": snapshot,
                "observed_delivery": delivery}


def create_runtime(config, host):
    return Runtime(config, host)
"""


def _plugin_node(config, plugin_env, *, files=None, profile="dangerous", formal_delivery=False, **runtime_config):
    plugin_env(
        "semantic-private",
        """manifest_version: 1
agents:
  semantic_modeling:
    description: Author semantic models with a private runtime.
    runtime_factory: '{pkg}.runtime:create_runtime'
""",
        files={"runtime.py": _RUNTIME},
    )
    config.active_profile_name = profile
    config.permissions_config = get_profile(profile)
    config.agentic_nodes["semantic_modeling"] = {
        "node_class": "configurable",
        "source": {"plugin": "semantic-private", "agent": "semantic_modeling"},
        "runtime_config": runtime_config,
        "tools": [
            "semantic_tools.list_existing_osi_semantic_models",
            "semantic_tools.plan_osi_semantic_model_target",
            "semantic_tools.upsert_osi_datasets",
            "semantic_tools.upsert_osi_metrics",
            "semantic_tools.validate",
            "filesystem_tools.read_file",
        ],
        "scoped_context": {
            "datasource": config.current_datasource,
            "project_files": files
            if files is not None
            else [f"subject/semantic_models/{config.current_datasource}/**"],
        },
    }
    if formal_delivery:
        config.agentic_nodes["semantic_modeling"]["tools"].append("semantic_tools.submit_semantic_delivery")
    return create_interactive_node("semantic_modeling", config, execution_mode="workflow")


async def _run(node):
    node.input = create_node_input("Create a school count model", node)
    return [action async for action in node.execute_stream()]


@pytest.mark.asyncio
@pytest.mark.parametrize("formal_delivery", [False, True], ids=["legacy", "confirmed-delivery"])
async def test_private_runtime_authors_and_queries_using_only_injected_host(
    real_agent_config, mock_llm_create, plugin_env, formal_delivery
):
    description = "School metadata " * 1000
    node = _plugin_node(real_agent_config, plugin_env, formal_delivery=formal_delivery, description=description)
    delivery = {
        "status": "generated",
        "output": "Authored school count",
        "knowledge_sources": ["schools"],
        "decisions": ["Count rows"],
    }
    responses = [MockLLMResponse(content="Authored school count")]
    if formal_delivery:
        responses.append(MockLLMResponse(content="", tool_calls=[MockToolCall("submit_semantic_delivery", delivery)]))
    mock_llm_create.reset(responses=responses)
    try:
        actions = await _run(node)
        assert node.result.success is True, node.result.error
        result = actions[-1].output
        assert len(mock_llm_create.call_history) == (2 if formal_delivery else 1)
        assert result["observed_delivery"] == (
            {**delivery, "blocker_code": None, "skip_reason": None} if formal_delivery else None
        )
        assert ("Confirm the outcome of this turn" in mock_llm_create.call_history[-1]["prompt"]) is formal_delivery
        path = Path(real_agent_config.project_root) / result["semantic_models"][0]
        document = yaml.safe_load(path.read_text())
        assert result["snapshot"]["document"] == document
        assert result["snapshot"]["document"]["datasets"][0]["description"] == description
        uid = metric_uid(document["metrics"][0])
        assert len(uid) == 24
        rows = MetricRAG(node.agent_config).search_all_metrics()
        assert [(item["name"], item["uid"]) for item in rows] == [("school_count", uid)]
        queried = node.semantic_tools.query_metrics(metrics=["school_count"])
        assert queried.success == 1, queried.error
        cached = node.semantic_tools.get_cached_query_metrics_result(queried.result["result_id"])
        rows = cached["data"]
        oracle = node._semantic_authoring_session.db_func_tool.connector.execute_query(
            "SELECT COUNT(*) AS school_count FROM schools", result_format="list"
        )
        assert oracle.success is True, oracle.error
        assert len(rows) == 1
        assert float(rows[0]["school_count"]) == oracle.sql_return[0]["school_count"]
        # Required reference files are readable without granting unrelated files.
        references = list((Path(node._resolve_session_data_dir()) / "semantic_authoring").rglob("osi-core.yaml"))
        assert len(references) == 1
        read = await node._host.call_tool("filesystem_tools.read_file", {"path": str(references[0])})
        assert read["success"] == 1, read
        with pytest.raises(DatusException, match="project_files"):
            await node._host.call_tool("filesystem_tools.read_file", {"path": "unselected.txt"})
        assert node.agent_config.current_datasource == real_agent_config.current_datasource
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_failed_kb_reconciliation_preserves_failure_and_rolls_back_new_artifact(
    real_agent_config, mock_llm_create, plugin_env, monkeypatch
):
    from datus.tools.func_tool.generation_tools import GenerationTools

    node = _plugin_node(real_agent_config, plugin_env)
    monkeypatch.setattr(
        GenerationTools, "sync_osi_to_db", lambda *args, **kwargs: {"success": False, "error": "KB unavailable"}
    )
    mock_llm_create.reset(responses=[MockLLMResponse(content="Authored school count")])
    try:
        await _run(node)
        assert node.result.success is False
        assert "KB unavailable" in node.result.error
        assert not list(
            real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource).rglob(
                "school_model.yml"
            )
        )
        assert MetricRAG(node.agent_config).search_all_metrics() == []
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runtime_config,error",
    [
        ({"omit_complete": True}, "Complete semantic authoring"),
        ({"mutate_after_reconcile": True}, "reconciliation"),
    ],
)
async def test_post_reconciliation_failure_keeps_kb_matched_to_published_artifact(
    real_agent_config, mock_llm_create, plugin_env, runtime_config, error
):
    node = _plugin_node(real_agent_config, plugin_env, **runtime_config)
    mock_llm_create.reset(responses=[MockLLMResponse(content="Authored school count")])
    try:
        await _run(node)
        assert node.result.success is False
        assert error in node.result.error
        target = Path(node._semantic_authoring_session.osi_target_state.selected_path)
        document = yaml.safe_load(target.read_text())
        assert document["datasets"][0]["description"] == "Schools"
        assert [field["name"] for field in document["datasets"][0]["fields"]] == ["CDSCode"]
        rows = MetricRAG(node.agent_config).search_all_metrics()
        assert [(item["name"], item["uid"]) for item in rows] == [("school_count", metric_uid(document["metrics"][0]))]
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "profile,files,error",
    [
        ("normal", None, "permission"),
        ("dangerous", ["public/**"], "project_files"),
    ],
)
async def test_private_runtime_cannot_bypass_caller_permissions_or_file_scope(
    real_agent_config, mock_llm_create, plugin_env, profile, files, error
):
    node = _plugin_node(real_agent_config, plugin_env, profile=profile, files=files)
    try:
        await _run(node)
        assert node.result.success is False
        assert error in node.result.error.lower()
        assert mock_llm_create.call_history == []
        assert not list(
            real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource).rglob("*.yml")
        )
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_completion_before_reconciliation_fails_and_restores_the_target(
    real_agent_config, mock_llm_create, plugin_env
):
    node = _plugin_node(real_agent_config, plugin_env, premature_complete=True)
    mock_llm_create.reset(responses=[MockLLMResponse(content="Authored school count")])
    try:
        await _run(node)
        assert node.result.success is False
        assert "has not been reconciled" in node.result.error
        assert not list(
            real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource).rglob("*.yml")
        )
        assert MetricRAG(node.agent_config).search_all_metrics() == []
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_authoring_inventory_and_target_selection_respect_the_selected_file(
    real_agent_config, mock_llm_create, plugin_env
):
    model_dir = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "hidden.yml").write_text("name: school_model\ndatasets: [invalid", encoding="utf-8")
    selected = f"subject/semantic_models/{real_agent_config.current_datasource}/school_model.yml"
    node = _plugin_node(real_agent_config, plugin_env, files=[selected])
    mock_llm_create.reset(responses=[MockLLMResponse(content="Authored school count")])
    try:
        await _run(node)
        assert node.result.success is True, node.result.error
        inventory = await node._host.call_tool("semantic_tools.list_existing_osi_semantic_models", {})
        assert inventory["success"] == 1, inventory
        assert inventory["result"]["files_scanned"] == 1
        assert inventory["result"]["issues"] == []
        assert [model["semantic_model_file"] for model in inventory["result"]["semantic_models"]] == [selected]
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_pure_config_authoring_receives_host_completion_without_a_private_runtime(
    real_agent_config, mock_llm_create, plugin_env
):
    from tests.unit_tests.mock_llm_model import MockToolCall

    seed = _plugin_node(real_agent_config, plugin_env)
    await seed.aclose()
    declaration = real_agent_config.agentic_nodes["semantic_modeling"]
    declaration.pop("source")
    declaration.pop("runtime_config")
    declaration["instructions"] = "Author the requested semantic model with the selected native tools."
    real_agent_config.agentic_nodes["custom_semantic"] = real_agent_config.agentic_nodes.pop("semantic_modeling")
    node = create_interactive_node("custom_semantic", real_agent_config, execution_mode="workflow")
    target = f"subject/semantic_models/{real_agent_config.current_datasource}/school_model.yml"
    dataset = {
        "name": "schools",
        "source": "main.schools",
        "fields": [{"name": "CDSCode", "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "CDSCode"}]}}],
    }
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                tool_calls=[
                    MockToolCall("list_existing_osi_semantic_models", {}),
                    MockToolCall("plan_osi_semantic_model_target", {"semantic_model_name": "school_model"}),
                    MockToolCall(
                        "upsert_osi_datasets",
                        {"path": target, "create_model_name": "school_model", "datasets_json": [dataset]},
                    ),
                ],
                content="Created a reusable dataset",
            )
        ]
    )
    try:
        actions = await _run(node)
        assert node.result.success is True, node.result.error
        assert actions[-1].output["semantic_models"] == [target]
        assert Path(real_agent_config.project_root, target).is_file()
        from datus.storage.semantic_dataset.store import SemanticDatasetRAG

        fields = SemanticDatasetRAG(node.agent_config).list_fields("school_model", "schools")
        assert [field["name"] for field in fields] == ["CDSCode"]
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.timeout(10)
async def test_cancelled_plugin_turn_rolls_back_authored_files_before_reconciliation(
    real_agent_config, mock_llm_create, plugin_env, monkeypatch
):
    import asyncio

    node = _plugin_node(real_agent_config, plugin_env)
    entered = asyncio.Event()
    blocked = asyncio.Event()

    async def stream(**kwargs):
        entered.set()
        await blocked.wait()
        if False:
            yield

    monkeypatch.setattr(mock_llm_create, "generate_with_tools_stream", stream)
    task = asyncio.create_task(_run(node))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        target = Path(node._semantic_authoring_session.osi_target_state.selected_path)
        assert target.is_file()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not target.exists()
        assert MetricRAG(node.agent_config).search_all_metrics() == []
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await node.aclose()


@pytest.mark.ci
@pytest.mark.parametrize("node_class", [SemanticModelingAgenticNode, ConfigurableAgenticNode])
def test_finalization_explains_the_stage_of_an_invalid_json_error(monkeypatch, tmp_path, node_class):
    session = SemanticAuthoringSession(Mock(project_root=tmp_path))
    session.osi_target_state.selected = {"semantic_model_name": "market_asset"}
    failure = JSONDecodeError("Expecting value", "", 0)
    monkeypatch.setattr(session, "snapshot", Mock(side_effect=failure))

    with pytest.raises(JSONDecodeError) as raised:
        session.prepare_artifact()

    assert raised.value is failure
    assert node_class._format_execution_error(raised.value) == (
        "Could not prepare semantic model 'market_asset'. Invalid JSON (Expecting value: line 1 column 1 (char 0))"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent", "generated"),
    [
        ("builtin", True),
        ("builtin", False),
        ("configurable-formal", True),
        ("configurable", True),
        ("configurable", False),
        ("plugin", True),
        ("plugin", False),
    ],
)
async def test_deleting_an_absent_metric_reconciles_only_on_delivery(
    real_agent_config, mock_llm_create, plugin_env, agent, generated
):
    real_agent_config.active_profile_name = "dangerous"
    real_agent_config.permissions_config = get_profile("dangerous")
    model = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource) / "schools.yml"
    model.parent.mkdir(parents=True, exist_ok=True)
    original = b"""version: 0.3.0.dev0
name: schools
datasets:
  - name: schools
    source: main.schools
    fields:
      - name: CDSCode
        expression:
          dialects: [{dialect: ANSI_SQL, expression: CDSCode}]
metrics: []
"""
    model.write_bytes(original)
    metric_store = MetricRAG(real_agent_config)
    metric_store.upsert_batch(
        [
            {
                "name": "missing_metric",
                "semantic_model_name": "schools",
                "subject_path": ["Schools"],
                "description": "A stale projection",
                "yaml_path": str(model),
            }
        ]
    )
    assert [r["name"] for r in metric_store.list_artifact_rows(str(model))] == ["missing_metric"]
    relative = model.relative_to(real_agent_config.project_root).as_posix()
    formal = agent in {"builtin", "configurable-formal"}
    if agent == "builtin":
        node = SemanticModelingAgenticNode(real_agent_config)
    else:
        spec = {
            "node_class": "configurable",
            "tools": ["list_existing_osi_semantic_models", "bind_osi_semantic_model_target", "delete_osi_metrics"],
            "scoped_context": {"datasource": real_agent_config.current_datasource, "project_files": [relative]},
        }
        if formal:
            spec["tools"].append("submit_semantic_delivery")
        if agent == "plugin":
            plugin_env(
                "cleaner",
                """manifest_version: 1
agents:
  cleanup:
    runtime_factory: '{pkg}.runtime:create_runtime'
""",
                files={
                    "runtime.py": """
import json

class Runtime:
    def __init__(self, host):
        self.authoring = host.semantic_authoring

    async def prepare_turn(self, context):
        await self.authoring.begin_draft()

    async def finalize(self, result, context):
        state = await self.authoring.state()
        response = result["response"]
        envelope = json.loads(response) if response.startswith("{") else {}
        if envelope.get("status") == "generated" and state["pending_kb_reconcile"]:
            snapshot = await self.authoring.prepare()
            await self.authoring.publish({}, expected_revision=snapshot["artifact_sha256"])
            await self.authoring.reconcile()
            await self.authoring.complete()
        return {"draft_state": state}

def create_runtime(config, host):
    return Runtime(host)
"""
                },
            )
            spec["source"] = {"plugin": "cleaner", "agent": "cleanup"}
        real_agent_config.agentic_nodes["cleanup"] = spec
        node = create_interactive_node("cleanup", real_agent_config)

    reply = '{"status":"generated","output":"Removed the stale metric."}' if generated else "The YAML is already clean."
    calls = []
    if agent != "builtin":
        calls.append(MockToolCall("bind_osi_semantic_model_target", {"semantic_model_name": "schools"}))
    if formal and generated:
        calls.append(MockToolCall("submit_semantic_delivery", {"status": "generated", "output": "Before cleanup"}))
    calls.append(MockToolCall("delete_osi_metrics", {"path": relative, "metric_names": ["missing_metric"]}))
    responses = [MockLLMResponse(content=reply, tool_calls=calls)]
    if formal:
        confirmation = (
            [MockToolCall("submit_semantic_delivery", {"status": "generated", "output": "Removed the stale metric."})]
            if generated
            else []
        )
        responses.append(MockLLMResponse(content=reply, tool_calls=confirmation))
    mock_llm_create.reset(responses=responses)
    node.input = create_node_input("Check the missing metric.", node)
    try:
        actions = [action async for action in node.execute_stream()]
        result = actions[-1].output
        assert result["success"] is True, result
        assert len(mock_llm_create.call_history) == (2 if formal else 1)
        assert ("Confirm the outcome of this turn" in mock_llm_create.call_history[-1]["prompt"]) is formal
        submissions = [
            entry["output"] for entry in mock_llm_create.tool_results if entry["tool"] == "submit_semantic_delivery"
        ]
        assert [submission["success"] for submission in submissions] == ([0, 1] if formal and generated else [])
        assert all("submit skipped" in submission["error"] for submission in submissions if not submission["success"])
        deletion = next(entry for entry in mock_llm_create.tool_results if entry["tool"] == "delete_osi_metrics")
        assert deletion["output"]["result"]["already_absent"] == ["missing_metric"]
        assert model.read_bytes() == original
        assert [r["name"] for r in metric_store.list_artifact_rows(str(model))] == (
            [] if generated else ["missing_metric"]
        )
        assert result.get("draft_state") == (
            {
                "selected": True,
                "changed": True,
                "net_changed": False,
                "pending_kb_reconcile": True,
                "delivery": None,
                "delivery_stale": False,
            }
            if agent == "plugin"
            else None
        )
        assert result["response"] == ("Removed the stale metric." if generated and formal else reply)
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"status": "generated", "output": "  "}, "non-empty output"),
        ({"status": "generated", "output": "Ready"}, "submit skipped"),
        ({"status": "blocked", "output": "Missing target"}, "blocker_code"),
        ({"status": "skipped", "output": "Nothing changed"}, "skip_reason"),
        ({"status": "generated", "output": "Ready", "skip_reason": "no_semantic_change"}, "skip_reason"),
        (
            {"status": "skipped", "output": "Nothing changed", "blocker_code": "semantic_model_required"},
            "blocker_code",
        ),
        (
            {
                "status": "blocked",
                "output": "Missing target",
                "blocker_code": "semantic_model_required",
                "skip_reason": "no_semantic_change",
            },
            "skip_reason",
        ),
    ],
)
async def test_delivery_tool_validates_outcome_before_recording(real_agent_config, arguments, error):
    session = SemanticAuthoringSession(real_agent_config)
    tool = next(tool for tool in session.available_tools() if tool.name == "submit_semantic_delivery")
    assert tool.params_json_schema["properties"]["output"]["minLength"] == 1
    assert tool.params_json_schema["properties"]["status"]["enum"] == ["generated", "skipped", "blocked"]
    capability = TOOL_CAPABILITIES["semantic_tools.submit_semantic_delivery"]
    assert (capability.access, capability.direct_call) == ("write", False)

    accepted = session.submit_semantic_delivery("skipped", "No changes", skip_reason="no_semantic_change")
    assert accepted.success == 1
    previous = session.delivery_state()
    result = await tool.on_invoke_tool(None, json.dumps(arguments))
    assert result["success"] == 0
    assert error in result["error"]
    assert session.delivery_state() == previous


@pytest.mark.parametrize("changed_side", ["semantic", "plugin_revision", "plugin_change_flag"])
def test_delivery_tracks_both_draft_revisions(real_agent_config, tmp_path, changed_side):
    plugin = {"draft_id": "ontology-v1", "has_changes": changed_side == "plugin_revision"}
    session = SemanticAuthoringSession(real_agent_config, plugin_draft_state=lambda: plugin)
    path = tmp_path / "schools.yml"
    baseline = b"name: schools\n"
    path.write_bytes(baseline)
    session.osi_target_state.select(
        {
            "absolute_path": str(path),
            "semantic_model_file": path.name,
            "semantic_model_name": "schools",
            "artifact_sha256": hashlib.sha256(baseline).hexdigest(),
        },
        mode="bound",
    )
    if plugin["has_changes"]:
        result = session.submit_semantic_delivery("generated", "Ready", knowledge_sources=["schema"])
    else:
        result = session.submit_semantic_delivery(
            "skipped", "No changes", skip_reason="no_semantic_change", knowledge_sources=["schema"]
        )
    assert result.success == 1, result.error
    delivery = session.delivery_state()
    assert delivery["delivery"]["knowledge_sources"] == ["schema"]
    assert delivery["delivery_stale"] is False
    delivery["delivery"]["knowledge_sources"].append("caller mutation")
    assert session.delivery_submission["knowledge_sources"] == ["schema"]

    if changed_side == "semantic":
        session.osi_target_state.record_artifact_snapshot(path, baseline)
        path.write_bytes(b"name: schools\ndescription: Edited\n")
        session.osi_target_state.record_selected_write()
    elif changed_side == "plugin_revision":
        plugin.update(draft_id="ontology-v2", has_changes=True)
    else:
        plugin.update(has_changes=True)

    assert session.delivery_state() == {"delivery": None, "delivery_stale": True}
    for status, arguments in [
        ("skipped", {"skip_reason": "no_semantic_change"}),
        ("blocked", {"blocker_code": "semantic_model_required"}),
    ]:
        rejected = session.submit_semantic_delivery(status, "Draft pending", **arguments)
        assert rejected.success == 0
        assert "current draft has changes" in rejected.error
        assert session.delivery_state() == {"delivery": None, "delivery_stale": True}

    assert session.submit_semantic_delivery("generated", "Updated draft").success == 1
    assert session.delivery_submission["output"] == "Updated draft"
    session.begin_turn()
    assert session.delivery_state() == {"delivery": None, "delivery_stale": False}


def test_identical_metric_upsert_invalidates_skipped_delivery(real_agent_config, mock_llm_create):
    node = SemanticModelingAgenticNode(real_agent_config)
    session = node.authoring_session
    model = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource) / "schools.yml"
    model.parent.mkdir(parents=True, exist_ok=True)
    metric = {
        "name": "school_count",
        "expression": {"sql": "COUNT(*)"},
        "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"uid": "a" * 24}}],
    }
    dataset = {
        "name": "schools",
        "source": "main.schools",
        "fields": [{"name": "CDSCode", "expression": {"sql": "CDSCode"}}],
    }
    model.write_text(
        yaml.safe_dump(
            {"version": "0.3.0.dev0", "name": "schools", "datasets": [dataset], "metrics": [metric]}, sort_keys=False
        )
    )
    original = model.read_bytes()
    assert session.list_existing_osi_semantic_models().success == 1
    bound = session.bind_osi_semantic_model_target(semantic_model_name="schools")
    assert bound.success == 1, bound.error
    skipped = session.submit_semantic_delivery("skipped", "No changes", skip_reason="no_semantic_change")
    assert skipped.success == 1, skipped.error

    upserted = session.semantic_model_editing_tools.upsert_osi_metrics(str(model), [metric])

    assert upserted.success == 1, upserted.error
    assert upserted.result["unchanged"] == [metric["name"]]
    assert model.read_bytes() == original
    assert session.delivery_state() == {"delivery": None, "delivery_stale": True}
    assert session.submit_semantic_delivery("generated", "Ready to reconcile").success == 1


def test_delivery_checks_and_records_revision_under_artifact_lock(real_agent_config, tmp_path, monkeypatch):
    path = tmp_path / "schools.yml"
    baseline = b"name: schools\n"
    path.write_bytes(baseline)

    def plugin_draft_state():
        assert model_lock_held(path)
        return {"draft_id": "ontology-v1", "has_changes": True}

    session = SemanticAuthoringSession(real_agent_config, plugin_draft_state=plugin_draft_state)
    session.osi_target_state.select(
        {
            "absolute_path": str(path),
            "semantic_model_file": path.name,
            "semantic_model_name": "schools",
            "artifact_sha256": hashlib.sha256(baseline).hexdigest(),
        },
        mode="bound",
    )

    @contextmanager
    def observe_lock(target_path, *, load_before_lock=True):
        assert target_path == path
        assert load_before_lock is False
        with semantic_artifact_lock(target_path, load_before_lock=load_before_lock):
            yield
            assert session.delivery_submission["output"] == "Ready"

    monkeypatch.setattr(semantic_authoring_session, "semantic_artifact_lock", observe_lock)
    submitted = session.submit_semantic_delivery("generated", "Ready")
    assert submitted.success == 1, submitted.error


def test_reverted_draft_without_pending_work_accepts_skipped_delivery(real_agent_config, tmp_path):
    session = SemanticAuthoringSession(real_agent_config)
    path = tmp_path / "schools.yml"
    baseline = b"name: schools\n"
    path.write_bytes(baseline)
    session.osi_target_state.select(
        {
            "absolute_path": str(path),
            "semantic_model_file": path.name,
            "semantic_model_name": "schools",
            "artifact_sha256": hashlib.sha256(baseline).hexdigest(),
        },
        mode="bound",
    )
    session.osi_target_state.record_artifact_snapshot(path, baseline)
    path.write_bytes(b"name: schools\ndescription: Temporary\n")
    session.osi_target_state.record_selected_write()
    assert session.has_delivery_work() is True

    # Revert the file back to baseline so no net changes or pending KB work remain.
    path.write_bytes(baseline)
    assert session.has_delivery_work() is False
    generated = session.submit_semantic_delivery("generated", "Nothing to publish")
    assert generated.success == 0
    skipped = session.submit_semantic_delivery("skipped", "Reverted to baseline", skip_reason="no_semantic_change")
    assert skipped.success == 1, skipped.error
    assert session.delivery_submission["status"] == "skipped"


@pytest.fixture
def authoring_read_model(real_agent_config):
    model_dir = real_agent_config.path_manager.semantic_model_path(real_agent_config.current_datasource)
    model_dir.mkdir(parents=True, exist_ok=True)
    model = model_dir / "schools.yml"
    model.write_text(
        """version: 0.3.0.dev0
name: schools
datasets:
  - name: schools
    source: main.schools
    fields:
      - name: CDSCode
        expression:
          dialects: [{dialect: ANSI_SQL, expression: CDSCode}]
metrics:
  - name: school_count
    expression:
      dialects: [{dialect: ANSI_SQL, expression: "COUNT(*)"}]
    nonportable_extensions:
      - vendor_name: DATUS
        data: {v: "1.4", dataset: schools}
""",
        encoding="utf-8",
    )
    return model


COUNT_CHECK = {
    "name": "School count",
    "metric": "school_count",
    "reference_sql": "SELECT COUNT(*) AS n FROM schools",
    "reference_column": "n",
}


def _authoring_read_node(config, entrypoint, mode, *, project_files=None, metrics=None, source=None):
    config.active_profile_name = "dangerous"
    config.permissions_config = get_profile("dangerous")
    if entrypoint == "builtin":
        return SemanticModelingAgenticNode(config, execution_mode=mode)
    config.agentic_nodes["custom_semantic"] = {
        "node_class": "configurable",
        "tools": [
            "list_existing_osi_semantic_models",
            "write_semantic_model_plan_file",
            "get_metric",
            "query_metrics",
            "list_metrics",
            "validate",
            "verify_semantic_outputs",
            "upsert_osi_datasets",
            "upsert_osi_metrics",
            "execute_sql",
            "submit_semantic_delivery",
        ],
        "scoped_context": {
            "datasource": config.current_datasource,
            "project_files": project_files
            or [f"subject/semantic_models/{config.current_datasource}/**", ".datus/semantic-model-plans/**"],
            "metrics": metrics,
        },
    }
    if source is not None:
        config.agentic_nodes["custom_semantic"]["source"] = source
    return create_interactive_node("custom_semantic", config, execution_mode=mode)


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["builtin", "configurable"])
async def test_authoring_reads_before_selection_but_verification_requires_target(
    real_agent_config, authoring_read_model, mock_llm_create, entrypoint, monkeypatch
):
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    def unexpected_target_access(*args, **kwargs):
        pytest.fail("Target comparison started before target selection")

    monkeypatch.setattr(DosiRuntime, "artifact_metric_binding", unexpected_target_access)
    node = _authoring_read_node(real_agent_config, entrypoint, "interactive")
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                tool_calls=[
                    MockToolCall("list_existing_osi_semantic_models", {}),
                    MockToolCall("get_metric", {"name": "school_count"}),
                    MockToolCall("query_metrics", {"metrics": ["school_count"]}),
                    MockToolCall("validate", {}),
                    MockToolCall("verify_semantic_outputs", {"checks": [COUNT_CHECK]}),
                    MockToolCall("execute_sql", {"sql": "SELECT 1"}),
                ],
                content="Read an existing metric",
            )
        ]
    )
    try:
        await _run(node)
        results = {call["tool"]: call["output"] for call in mock_llm_create.tool_results}
        assert results["get_metric"]["success"] == 1, results["get_metric"]
        assert results["query_metrics"]["success"] == 1, results["query_metrics"]
        assert results["validate"] == {"success": 1, "error": None, "result": "valid"}
        refused = results["verify_semantic_outputs"]
        assert refused["success"] == 0
        assert refused["result"]["code"] == "semantic_model_required"
        assert refused["result"]["attempt"] == 1
        assert "list_existing_osi_semantic_models" in " ".join(refused["result"]["next_steps"])
        assert results["execute_sql"]["success"] == 1, results["execute_sql"]
        session = (
            node._get_semantic_authoring_session()
            if isinstance(node, ConfigurableAgenticNode)
            else node.authoring_session
        )
        with pytest.raises(RuntimeError, match="No semantic model is selected"):
            session.snapshot()
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["builtin", "configurable"])
@pytest.mark.parametrize(("mode", "status"), [("interactive", None), ("workflow", "blocked")])
async def test_authoring_missing_target_loop_stops_at_node_boundary(
    real_agent_config, mock_llm_create, monkeypatch, entrypoint, mode, status
):
    node = _authoring_read_node(real_agent_config, entrypoint, mode)
    generate = mock_llm_create.generate_with_tools_stream

    async def stream_with_usage(**kwargs):
        from contextlib import aclosing

        async with aclosing(generate(**kwargs)) as stream:
            await node._get_or_create_token_usage_hook().emit_manual(
                {"requests": 1, "input_tokens": 100, "output_tokens": 50, "total_tokens": 150}
            )
            async for action in stream:
                yield action

    monkeypatch.setattr(mock_llm_create, "generate_with_tools_stream", stream_with_usage)
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                tool_calls=[MockToolCall("verify_semantic_outputs", {"checks": [COUNT_CHECK]}) for _ in range(8)],
                content="This response should not be needed",
            )
        ]
    )
    try:
        actions = await _run(node)
        calls = [call["output"] for call in mock_llm_create.tool_results]
        assert len(calls) == 4
        assert [call["result"]["attempt"] for call in calls] == [1, 2, 3, 4]
        assert [call["result"]["repeat_blocked"] for call in calls] == [False, True, True, True]
        assert actions[-1].output["success"] is False
        assert actions[-1].output["status"] == status
        assert "No semantic model is selected" in actions[-1].output["response"]
        assert actions[-1].output["blocker_code"] == ("semantic_model_required" if mode == "workflow" else None)
        assert actions[-1].output["tokens_used"] == 150
        assert (await node.get_last_turn_usage()).total_tokens == 150
        saved_usage = node.session_manager.get_running_turn_usage(node.session_id)
        assert saved_usage["cumulative"]["total_tokens"] == 150
    finally:
        await node.aclose()


async def _call_authoring_tool(node, name, arguments):
    if isinstance(node, ConfigurableAgenticNode):
        return await node._host.call_tool(f"semantic_tools.{name}", arguments)
    tool = next(tool for tool in node.tools if tool.name == name)
    return await tool.on_invoke_tool(None, json.dumps(arguments))


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["builtin", "configurable"])
async def test_authoring_reads_only_the_draft_once_a_target_is_selected(
    real_agent_config, authoring_read_model, mock_llm_create, entrypoint
):
    other = authoring_read_model.with_name("other.yml")
    text = authoring_read_model.read_text().replace("name: schools\ndatasets", "name: other\ndatasets")
    other.write_text(text.replace("school_count", "other_count"), encoding="utf-8")
    node = _authoring_read_node(real_agent_config, entrypoint, "interactive")
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready")])

    async def count(metric):
        return await _call_authoring_tool(node, "query_metrics", {"metrics": [metric]})

    try:
        await _run(node)
        for metric in ("school_count", "other_count"):
            before = await count(metric)
            assert before["success"] == 1, before
        edited = await _call_authoring_tool(
            node,
            "upsert_osi_metrics",
            {
                "path": str(authoring_read_model),
                "metrics_json": [
                    {
                        "name": "school_count",
                        "expression": {"sql": "COUNT(*) + 1"},
                        "nonportable_extensions": [
                            {"vendor_name": "DATUS", "data": {"v": "1.4", "dataset": "schools"}}
                        ],
                    }
                ],
            },
        )
        assert edited["success"] == 1, edited
        after = await count("school_count")
        assert after["success"] == 1, after
        oracle = node.db_func_tool.connector.execute_query(
            "SELECT COUNT(*) + 1 AS n FROM schools", result_format="list"
        )
        assert after["result"].splitlines()[-1] == str(oracle.sql_return[0]["n"])
        hidden = await count("other_count")
        assert hidden["success"] == 0 and hidden["result"] is None
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["builtin", "configurable"])
async def test_authoring_planned_target_blocks_reads_until_written(
    real_agent_config, authoring_read_model, mock_llm_create, entrypoint
):
    node = _authoring_read_node(real_agent_config, entrypoint, "interactive")
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready")])
    try:
        await _run(node)
        path = authoring_read_model.with_name("draft.yml").relative_to(real_agent_config.project_root).as_posix()
        planned = await _call_authoring_tool(
            node,
            "write_semantic_model_plan_file",
            {"model_name": "draft", "semantic_model_file": path, "plan_json": {}},
        )
        assert planned["success"] == 1, planned
        for attempt in (1, 2):
            rejected = await _call_authoring_tool(node, "get_metric", {"name": "school_count"})
            assert rejected["success"] == 0
            assert rejected["result"]["attempt"] == attempt
            assert rejected["result"]["repeat_blocked"] == (attempt > 1)
            assert "Write the planned semantic model" in rejected["error"]

        document = yaml.safe_load(authoring_read_model.read_bytes())
        written = await _call_authoring_tool(
            node,
            "upsert_osi_datasets",
            {"path": path, "create_model_name": "draft", "datasets_json": document["datasets"]},
        )
        assert written["success"] == 1, written
        metric = document["metrics"][0]
        metric["name"] = "draft_count"
        written = await _call_authoring_tool(node, "upsert_osi_metrics", {"path": path, "metrics_json": [metric]})
        assert written["success"] == 1, written
        queried = await _call_authoring_tool(node, "query_metrics", {"metrics": ["draft_count"]})
        assert queried["success"] == 1, queried
        missing = await _call_authoring_tool(node, "get_metric", {"name": "school_count"})
        assert missing["success"] == 0 and missing["error"].startswith("error unknown_metric\n")
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_configurable_authoring_with_some_of_the_model_files_reads_only_its_target(
    real_agent_config, authoring_read_model, mock_llm_create
):
    hidden = authoring_read_model.with_name("hidden.yml")
    text = authoring_read_model.read_text().replace("name: schools\ndatasets", "name: hidden\ndatasets")
    hidden.write_text(text.replace("school_count", "hidden_count"), encoding="utf-8")
    visible = authoring_read_model.relative_to(real_agent_config.project_root).as_posix()
    node = _authoring_read_node(real_agent_config, "configurable", "interactive", project_files=[visible])
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready")])
    calls = [("list_metrics", {}), ("get_metric", {"name": "hidden_count"}), ("validate", {})]
    try:
        await _run(node)
        for name, arguments in calls:
            refused = await _call_authoring_tool(node, name, arguments)
            assert refused["success"] == 0 and refused["result"] is None
            assert "only some of the model files" in refused["error"] and "hidden" not in refused["error"]

        checked = await _call_authoring_tool(
            node, "verify_semantic_outputs", {"semantic_model_file": visible, "checks": [COUNT_CHECK]}
        )
        assert checked["success"] == 1, checked
        listed, missing, valid = [await _call_authoring_tool(node, *call) for call in calls]
        assert "school_count" in listed["result"] and "hidden" not in listed["result"]
        assert missing["success"] == 0
        assert valid["result"] == "valid"
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_authoring_repeat_tracker_counts_only_its_own_refusals_of_a_turn(
    real_agent_config, authoring_read_model, mock_llm_create, caplog
):
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    unchecked = MockToolCall("verify_semantic_outputs", {"checks": [COUNT_CHECK]})
    try:
        mock_llm_create.reset(
            responses=[
                MockLLMResponse(
                    tool_calls=[unchecked, unchecked, *[MockToolCall("get_metric", {"name": "unknown"})] * 6],
                    content="Still absent",
                )
            ]
        )
        with caplog.at_level("INFO", logger="datus.agent.semantic_authoring_session"):
            await _run(node)
        first, second, *unknown = [call["output"] for call in mock_llm_create.tool_results]
        assert (first["result"]["code"], first["result"]["attempt"]) == ("semantic_model_required", 1)
        assert (second["result"]["cause_code"], second["result"]["attempt"]) == ("semantic_model_required", 2)
        assert second["result"]["repeat_blocked"] is True
        assert "First semantic authoring failure" in caplog.text
        assert "Blocked repeated semantic authoring failure" in caplog.text
        # The engine answers each of its own failures, and none stops the turn.
        assert len(unknown) == 6
        assert all(answer["error"].startswith("error unknown_metric\n") for answer in unknown)
        assert node.result.response == "Still absent"

        mock_llm_create.reset(responses=[MockLLMResponse(tool_calls=[unchecked], content="Still no target")])
        await _run(node)
        assert mock_llm_create.tool_results[0]["output"]["result"]["attempt"] == 1
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_authoring_repeated_refusals_stop_the_turn_and_roll_back_the_draft(
    real_agent_config, authoring_read_model, mock_llm_create
):
    node = _authoring_read_node(real_agent_config, "builtin", "workflow")
    baseline = authoring_read_model.read_bytes()
    dataset = yaml.safe_load(baseline)["datasets"][0]
    dataset["description"] = "Pending draft edit"
    relative_path = authoring_read_model.relative_to(real_agent_config.project_root).as_posix()
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                tool_calls=[
                    MockToolCall("upsert_osi_datasets", {"path": relative_path, "datasets_json": [dataset]}),
                    *[
                        MockToolCall("get_metric", {"name": "school_count", "datasource": "elsewhere"})
                        for _ in range(8)
                    ],
                ],
                content="Unused response",
            )
        ]
    )
    try:
        actions = await _run(node)
        results = mock_llm_create.tool_results
        assert results[0]["output"]["success"] == 1, results[0]
        reads = [call["output"] for call in results if call["tool"] == "get_metric"]
        assert [result["result"]["attempt"] for result in reads] == [1, 2, 3, 4]
        final = actions[-1].output
        assert final["success"] is False
        assert final["status"] is None
        assert final["blocker_code"] is None
        assert "active datasource" in final["response"]
        assert authoring_read_model.read_bytes() == baseline
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["builtin", "configurable"])
async def test_authoring_mount_describes_target_contract_without_changing_standard_tools(
    real_agent_config, mock_llm_create, entrypoint
):
    node = _authoring_read_node(real_agent_config, entrypoint, "interactive")
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready")])
    try:
        await _run(node)
        standard = {tool.name: tool.description for tool in node.semantic_tools.available_tools()}
        mounted = {tool.name: tool.description for tool in node.tools}
        reads = {"list_metrics", "get_metric", "query_metrics", "validate"}
        if entrypoint == "builtin":
            groups = ["browse", "query", "compile", "modeling"]
            reads = set(dosi_tool_names(groups)) - {"list_models"}
        assert set(mounted) & set(dosi_tool_names()) == reads
        for name in reads:
            assert mounted[name].startswith(standard[name])
            assert "In semantic authoring this reads the existing models until" in mounted[name]
            assert "In semantic authoring" not in standard[name]
        assert "Supply semantic_model_file to resolve an existing model" in mounted["verify_semantic_outputs"]
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_authoring_cannot_use_unverifiable_kb_row_to_grant_metric_scope(
    real_agent_config, authoring_read_model, mock_llm_create
):
    kb = MetricRAG(real_agent_config)
    row = {
        "name": "school_count",
        "semantic_model_name": "schools",
        "subject_path": ["Schools"],
        "description": "School count",
    }
    kb.upsert_batch([row])
    node = _authoring_read_node(real_agent_config, "configurable", "interactive", metrics="Schools")
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready")])
    try:
        await _run(node)
        denied = await _call_authoring_tool(node, "get_metric", {"name": "school_count"})
        assert denied["success"] == 0
        assert denied["error"].startswith("error metric_not_allowed\n")
        kb.upsert_batch([{**row, "yaml_path": str(authoring_read_model)}])
        allowed = await _call_authoring_tool(node, "get_metric", {"name": "school_count"})
        assert allowed["success"] == 1, allowed
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("absolute_yaml_path", [True, False], ids=["absolute", "project-relative"])
async def test_draft_authoring_preserves_live_metric_subject_scope(
    real_agent_config, authoring_read_model, mock_llm_create, plugin_env, absolute_yaml_path
):
    plugin_env(
        "draft-reader",
        """manifest_version: 1
agents:
  custom_semantic:
    runtime_factory: '{pkg}.runtime:create_runtime'
""",
        files={
            "runtime.py": """
from types import SimpleNamespace

def create_runtime(config, host):
    async def prepare_turn(context):
        await host.semantic_authoring.begin_draft()
    return SimpleNamespace(prepare_turn=prepare_turn)
"""
        },
    )
    relative = authoring_read_model.relative_to(real_agent_config.project_root)
    outside_scope = authoring_read_model.with_name("hidden.yml")
    outside_scope.write_bytes(authoring_read_model.read_bytes())
    kb = MetricRAG(real_agent_config)
    row = {
        "name": "school_count",
        "semantic_model_name": "schools",
        "subject_path": ["Schools"],
        "description": "School count",
        "yaml_path": str(authoring_read_model if absolute_yaml_path else relative),
    }
    kb.upsert_batch([row])
    node = _authoring_read_node(
        real_agent_config,
        "configurable",
        "interactive",
        project_files=[relative.as_posix()],
        metrics="Schools",
        source={"plugin": "draft-reader", "agent": "custom_semantic"},
    )
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready")])
    metric = {"name": "school_count"}
    try:
        await _run(node)
        assert node.result.success is True, node.result.error
        draft_path = Path(node.semantic_tools.agent_config.project_root) / relative
        assert draft_path == node._semantic_draft.root / relative
        assert draft_path.read_bytes() == authoring_read_model.read_bytes()

        detail = await _call_authoring_tool(node, "get_metric", metric)
        listed = await _call_authoring_tool(node, "list_metrics", {})
        queried = await _call_authoring_tool(node, "query_metrics", {"metrics": ["school_count"]})
        assert detail["success"] == 1, detail
        assert listed["success"] == 1, listed
        assert "school_count" in listed["result"]
        assert queried["success"] == 1, queried

        kb.upsert_batch([{**row, "yaml_path": str(outside_scope)}])
        denied = await _call_authoring_tool(node, "get_metric", metric)
        assert denied["success"] == 0, denied
        assert denied["error"].startswith("error metric_not_allowed\n")
    finally:
        await node.aclose()


class TablePolicy:
    """Lets the tables it names be read. ``during`` runs while the engine asks it."""

    api_version = 1
    snapshot_json = json.dumps({"version": "tables", "policies": {}})

    def __init__(self, tables, during=lambda: None):
        self.tables, self.during = tables, during

    def validate_context(self, policy_context):
        return SimpleNamespace(allowed=True)

    def bind_read(self, *, read_context, policy_context):
        self.context_json = json.dumps({"datasource": read_context.datasource})
        return self

    def verify_context(self):
        pass

    def protect_reads(self, tables_json, *_):
        self.during()
        answers = []
        for table in json.loads(tables_json):
            if any(name in table for name in self.tables):
                columns = [{"name": "CDSCode", "is_text": True}]
                allow = {"rows": [], "columns": {}, "all_columns": columns, "source": {"bind": {"reference": table}}}
                answers.append({"allow": allow})
            else:
                answers.append({"deny": {"reason": f"{table} is outside the table scope"}})
        return json.dumps(answers)


def _require_policy(monkeypatch, policy):
    monkeypatch.setattr(
        "datus.tools.policy_runtime.collect_plugin_policy_runtime_factories",
        lambda active: {"table-scope": lambda _: policy},
    )


@pytest.mark.asyncio
async def test_authoring_query_is_bound_to_the_table_policy_despite_an_authorized_model_file(
    real_agent_config, authoring_read_model, mock_llm_create, monkeypatch
):
    allowed_tables = ["satscores"]
    _require_policy(monkeypatch, TablePolicy(allowed_tables))
    visible = authoring_read_model.relative_to(real_agent_config.project_root).as_posix()
    node = _authoring_read_node(real_agent_config, "configurable", "interactive", project_files=[visible])
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready")])
    try:
        await _run(node)
        listed = await _call_authoring_tool(node, "get_metric", {"name": "school_count"})
        assert listed["success"] == 1, listed
        denied = await _call_authoring_tool(node, "query_metrics", {"metrics": ["school_count"]})
        assert denied["success"] == 0 and denied["result"] is None, denied
        assert "outside the table scope" in denied["error"], denied
        allowed_tables.append("schools")
        permitted = await _call_authoring_tool(node, "query_metrics", {"metrics": ["school_count"]})
        assert permitted["success"] == 1, permitted
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_authoring_query_in_flight_gives_no_rows_once_a_target_is_selected(
    real_agent_config, authoring_read_model, mock_llm_create, monkeypatch
):
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    selections = []

    def select():
        if not selections:
            session = node.authoring_session
            session.list_existing_osi_semantic_models()
            selections.append(session.bind_osi_semantic_model_target(semantic_model_name="schools"))

    _require_policy(monkeypatch, TablePolicy(["schools"], during=select))
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready")])
    try:
        await _run(node)
        args = {"metrics": ["school_count"]}
        stale = await _call_authoring_tool(node, "query_metrics", args)
        assert selections and selections[0].success == 1, (selections, stale)
        assert stale["success"] == 0 and stale["result"] is None
        assert "changed while the call was running" in stale["error"]
        current = await _call_authoring_tool(node, "query_metrics", args)
        assert current["success"] == 1, current
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation", ["upsert_osi_datasets", "delete_osi_datasets", "upsert_osi_metrics", "delete_osi_metrics", "edit_file"]
)
async def test_direct_file_edit_pins_only_an_existing_model(
    real_agent_config, authoring_read_model, mock_llm_create, operation
):
    model = authoring_read_model
    document = yaml.safe_load(model.read_bytes())
    dataset = document["datasets"][0]
    document["datasets"].append({**dataset, "name": "obsolete"})
    model.write_text(yaml.safe_dump(document))
    baseline = model.read_bytes()
    metric = document["metrics"][0]
    arguments = {
        "upsert_osi_datasets": {"datasets_json": [{**dataset, "description": "Updated dataset"}]},
        "delete_osi_datasets": {"dataset_names": ["obsolete"]},
        "upsert_osi_metrics": {"metrics_json": [{**metric, "description": "Updated metric"}]},
        "delete_osi_metrics": {"metric_names": ["school_count"]},
        "edit_file": {
            "old_string": "name: schools\nversion:",
            "new_string": "name: schools\ndescription: Edited\nversion:",
        },
    }[operation]
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    try:
        typo = model.with_name("typo.yml")
        missing = await _call_authoring_tool(node, operation, {"path": str(typo), **arguments})
        assert missing["success"] == 0 and "file not found" in missing["error"]
        assert not typo.exists()
        result = await _call_authoring_tool(node, operation, {"path": str(model), **arguments})
        assert result["success"] == 1, result
        assert model.read_bytes() != baseline
        state = node.authoring_session.osi_target_state
        assert state.selected_path == str(model)
        assert state.artifact_snapshot_content == baseline
        assert state.artifact_sha256 == hashlib.sha256(model.read_bytes()).hexdigest()
        other = model.with_name("other.yml")
        other.write_bytes(baseline.replace(b"name: schools\nversion:", b"name: other\nversion:"))
        other_baseline = other.read_bytes()
        denied = await _call_authoring_tool(node, operation, {"path": str(other), **arguments})
        assert denied["success"] == 0 and "refusing target" in denied["error"]
        assert other.read_bytes() == other_baseline
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["builtin", "configurable"])
async def test_direct_business_verification_selects_and_queries_exact_model(
    real_agent_config, authoring_read_model, mock_llm_create, entrypoint
):
    node = _authoring_read_node(real_agent_config, entrypoint, "interactive")
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready")])
    try:
        await _run(node)
        result = await _call_authoring_tool(
            node,
            "verify_semantic_outputs",
            {
                "semantic_model_file": str(authoring_read_model),
                "checks": [
                    {
                        "name": "School count",
                        "metric": "school_count",
                        "reference_sql": "SELECT COUNT(*) AS n FROM schools",
                        "reference_column": "n",
                    }
                ],
            },
        )
        assert result["success"] == 1, result
        assert result["result"]["checks"][0]["status"] == "passed", result
    finally:
        await node.aclose()


def test_direct_plan_uses_repairable_baseline_and_rejects_ambiguous_name(
    real_agent_config, mock_llm_create, authoring_read_model
):
    model = authoring_read_model
    document = yaml.safe_load(model.read_bytes())
    document["version"] = "unsupported"
    content = yaml.safe_dump(document).encode()
    model.write_bytes(content)
    model.with_name("candidate.yaml").write_bytes(content)
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    writer = node.authoring_session.semantic_plan_file_tool
    proposal = {"metrics": [{"name": "new_count", "kind": "compose", "depends_on": ["school_count"]}]}

    ambiguous = writer.write_semantic_model_plan_file("schools", proposal)
    assert ambiguous.success == 0 and "multiple files" in ambiguous.error
    saved = writer.write_semantic_model_plan_file("schools", proposal, semantic_model_file=str(model))
    assert saved.success == 1, saved.error
    revised = writer.write_semantic_model_plan_file("schools", proposal, semantic_model_file=" \t")
    assert revised.success == 1, revised.error
    assert (revised.result["path"], revised.result["revision"]) == (saved.result["path"], 2)
    graph = json.loads((Path(real_agent_config.project_root) / saved.result["path"]).read_text())
    assert "needs repair" in graph["plan"]["summary"]
    assert {item["id"] for item in graph["nodes"]} >= {"metric:school_count", "metric:new_count"}
    assert model.read_bytes() == content
    assert node.authoring_session.osi_target_state.artifact_sha256 == hashlib.sha256(content).hexdigest()


def test_named_plan_and_edit_use_legacy_wrapper_baseline(real_agent_config, mock_llm_create, authoring_read_model):
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    document = yaml.safe_load(authoring_read_model.read_bytes())
    document.pop("version")
    document["description"] = "Original description"
    document["metrics"][0]["nonportable_extensions"][0]["data"]["uid"] = "legacyuid123456789abc"
    model = authoring_read_model.rename(authoring_read_model.with_name("legacy.yaml"))
    content = yaml.safe_dump({"version": "0.2.0.dev0", "semantic_model": [document]}).encode()
    model.write_bytes(content)
    original_mtime = model.stat().st_mtime_ns

    result = node.authoring_session.semantic_plan_file_tool.write_semantic_model_plan_file(
        "schools", {"metrics": [{"name": "new_count", "kind": "compose", "depends_on": ["school_count"]}]}
    )

    assert result.success == 1, result.error
    graph = json.loads((Path(real_agent_config.project_root) / result.result["path"]).read_text())
    assert graph["plan"]["model_file"] == model.relative_to(real_agent_config.project_root).as_posix()
    assert {item["id"] for item in graph["nodes"]} >= {"metric:school_count", "metric:new_count"}
    assert node.osi_target_state.artifact_sha256 == hashlib.sha256(content).hexdigest()
    assert (model.read_bytes(), model.stat().st_mtime_ns) == (content, original_mtime)

    edited = node.authoring_session.filesystem_func_tool.edit_file(
        str(model), "Original description", "Updated description"
    )
    assert edited.success == 1, edited.error
    updated = yaml.safe_load(model.read_bytes())
    assert updated["description"] == "Updated description"
    assert metric_uid(updated["metrics"][0]) == "legacyuid123456789abc"
    assert node.authoring_session.rollback()
    assert model.read_bytes() == content


def test_edit_repairs_unparseable_model_and_keeps_original_bytes_for_rollback(
    real_agent_config, mock_llm_create, authoring_read_model
):
    model = authoring_read_model
    baseline = model.read_bytes()
    broken = baseline + b"broken: [\r\n"
    model.write_bytes(broken)
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    repaired = node.authoring_session.filesystem_func_tool.edit_file(str(model), "broken: [\n", "")
    assert repaired.success == 1, repaired.error
    assert yaml.safe_load(model.read_bytes())["name"] == "schools"
    assert node.authoring_session.rollback()
    assert model.read_bytes() == broken


@pytest.mark.parametrize("conflict", ["occupied", "duplicate", "inline", "inline-with-flat-model"])
def test_explicit_model_creation_refuses_project_identity_conflicts(
    real_agent_config, mock_llm_create, authoring_read_model, conflict
):
    from tests.unit_tests.tools.func_tool.test_osi_target_tools import _write_mapping

    model = authoring_read_model
    document = yaml.safe_load(model.read_bytes())
    target = model if conflict == "occupied" else model.with_name("new_model.yaml")
    if conflict.startswith("inline"):
        _write_mapping(Path(real_agent_config.project_root) / "subject/ontology/northstar.mapping.yaml")
        if conflict == "inline":
            model.unlink()
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    old_content = target.read_bytes() if target.exists() else None
    result = node.authoring_session.semantic_model_editing_tools.upsert_osi_datasets(
        str(target), document["datasets"], create_model_name="schools" if conflict == "duplicate" else "new_model"
    )
    expected = {"occupied": "already exists", "duplicate": "model name conflicts"}
    assert result.success == 0 and expected.get(conflict, "inline model") in result.error
    assert (target.read_bytes() if target.exists() else None) == old_content
    assert node.authoring_session.osi_target_state.selected is None


def test_explicit_model_creation_rejects_legacy_wrapper_duplicate(
    real_agent_config, mock_llm_create, authoring_read_model
):
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    model = authoring_read_model
    document = yaml.safe_load(model.read_bytes())
    document.pop("version")
    content = yaml.safe_dump({"version": "0.2.0.dev0", "semantic_model": [document]}).encode()
    model.write_bytes(content)
    original_mtime = model.stat().st_mtime_ns
    target = model.with_name("duplicate.yaml")

    result = node.authoring_session.semantic_model_editing_tools.upsert_osi_datasets(
        str(target), document["datasets"], create_model_name="schools"
    )

    assert result.success == 0
    assert result.error == "The model name conflicts with another artifact in this datasource"
    assert not target.exists()
    assert (model.read_bytes(), model.stat().st_mtime_ns) == (content, original_mtime)
