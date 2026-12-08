# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Run a dependency-free plugin against the actual host, Dosi, SQLite and KB."""

import csv
import hashlib
import io
import json
from contextlib import contextmanager
from json import JSONDecodeError
from pathlib import Path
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
from datus.tools.semantic_tools.metric_identity import metric_uid
from datus.utils.exceptions import DatusException
from datus.utils.query_result_text import parse_query_result_text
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
        await self.call("list_existing_osi_semantic_models", {})
        selected = await self.call("plan_osi_semantic_model_target", {"semantic_model_name": "school_model"})
        path = selected["semantic_model_file"]
        await self.call("upsert_osi_datasets", {"path": path, "datasets_json": [{
            "name": "schools", "source": "main.schools", "description": self.config.get("description", "Schools"),
            "fields": [{"name": "CDSCode", "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "CDSCode"}]}}]
        }]})
        await self.call("upsert_osi_metrics", {"path": path, "metrics_json": [{
            "name": "school_count", "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "COUNT(*)"}]},
            "custom_extensions": [{"vendor_name": "DATUS", "data": '{"v":"1.4","dataset":"schools","subject_path":["schools"]}'}]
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
            "semantic_tools.validate_semantic",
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
        cached = node.semantic_tools.get_cached_query_metrics_result(parse_query_result_text(queried.result).result_id)
        rows = list(csv.DictReader(io.StringIO(cached["csv"])))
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
                    MockToolCall("upsert_osi_datasets", {"path": target, "datasets_json": [dataset]}),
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
    original = b"""version: 0.2.0.dev0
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
    calls = [
        MockToolCall("list_existing_osi_semantic_models", {}),
        MockToolCall("bind_osi_semantic_model_target", {"semantic_model_name": "schools"}),
        MockToolCall("delete_osi_metrics", {"path": relative, "metric_names": ["missing_metric"]}),
    ]
    if formal and generated:
        calls.insert(2, MockToolCall("submit_semantic_delivery", {"status": "generated", "output": "Before cleanup"}))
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
        "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "COUNT(*)"}]},
        "custom_extensions": [{"vendor_name": "DATUS", "data": json.dumps({"uid": "a" * 24})}],
    }
    dataset = {
        "name": "schools",
        "source": "main.schools",
        "fields": [{"name": "CDSCode", "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "CDSCode"}]}}],
    }
    model.write_text(
        yaml.safe_dump(
            {"version": "0.2.0.dev0", "name": "schools", "datasets": [dataset], "metrics": [metric]}, sort_keys=False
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
