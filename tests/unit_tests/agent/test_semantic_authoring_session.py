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
import pytest_asyncio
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
            "validate_semantic",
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
async def test_authoring_reads_before_selection_but_validation_requires_target(
    real_agent_config, authoring_read_model, mock_llm_create, entrypoint, monkeypatch
):
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    def unexpected_target_access(*args, **kwargs):
        pytest.fail("Target validation or comparison started before target selection")

    monkeypatch.setattr(DosiRuntime, "validate_semantic", unexpected_target_access)
    monkeypatch.setattr(DosiRuntime, "artifact_metric_binding", unexpected_target_access)
    node = _authoring_read_node(real_agent_config, entrypoint, "interactive")
    check = {
        "name": "School count",
        "metric": "school_count",
        "reference_sql": "SELECT COUNT(*) AS n FROM schools",
        "reference_column": "n",
    }
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                tool_calls=[
                    MockToolCall("list_existing_osi_semantic_models", {}),
                    MockToolCall("get_metric", {"name": "school_count"}),
                    MockToolCall("query_metrics", {"metrics": ["school_count"]}),
                    MockToolCall("validate_semantic", {}),
                    MockToolCall("verify_semantic_outputs", {"checks": [check]}),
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
        for name in ("validate_semantic", "verify_semantic_outputs"):
            assert results[name]["success"] == 0
            assert results[name]["result"]["code"] == "semantic_model_required"
            assert results[name]["result"]["attempt"] == 1
            assert "list_existing_osi_semantic_models" in " ".join(results[name]["result"]["next_steps"])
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
                tool_calls=[MockToolCall("validate_semantic", {}) for _ in range(8)],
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
async def test_authoring_bound_query_reads_edits_and_pins_cached_pages(
    real_agent_config, authoring_read_model, mock_llm_create, entrypoint
):
    node = _authoring_read_node(real_agent_config, entrypoint, "interactive")
    original = {"metrics": ["school_count"], "page_size": 1}
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready")])
    try:
        await _run(node)
        before = await _call_authoring_tool(node, "query_metrics", original)
        assert before["success"] == 1, before
        before_id = parse_query_result_text(before["result"]).result_id
        assert before_id

        bound = await _call_authoring_tool(
            node, "validate_semantic", {"semantic_model_file": str(authoring_read_model)}
        )
        assert bound["success"] == 1, bound
        expired = await _call_authoring_tool(node, "query_metrics", {"result_id": before_id})
        assert expired["success"] == 0
        assert "expired" in expired["error"]

        pinned = await _call_authoring_tool(node, "query_metrics", original)
        assert pinned["success"] == 1, pinned
        pinned_id = parse_query_result_text(pinned["result"]).result_id
        current = await _call_authoring_tool(node, "query_metrics", {"result_id": pinned_id})
        assert current["success"] == 1, current
        wrong_source = node.semantic_tools.query_metrics(metrics=["school_count"], datasource="unselected")
        assert wrong_source.success == 0
        assert wrong_source.result["code"] == "semantic_model_datasource_mismatch"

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
        stale = await _call_authoring_tool(node, "query_metrics", {"result_id": pinned_id})
        assert stale["success"] == 0
        assert "expired" in stale["error"]
        new = await _call_authoring_tool(node, "query_metrics", original)
        assert new["success"] == 1, new
        new_id = parse_query_result_text(new["result"]).result_id
        cache = node.semantic_tools.get_cached_query_metrics_result(new_id)
        count = next(csv.DictReader(io.StringIO(cache["csv"])))["school_count"]
        oracle = node.db_func_tool.connector.execute_query(
            "SELECT COUNT(*) + 1 AS n FROM schools", result_format="list"
        )
        assert float(count) == oracle.sql_return[0]["n"]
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
        assert missing["result"]["code"] == "unknown_metric"
        assert missing["result"]["attempt"] == 1
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_configurable_authoring_catalog_and_navigation_use_the_same_authorized_artifact(
    real_agent_config, authoring_read_model, mock_llm_create
):
    hidden = authoring_read_model.with_name("hidden.yml")
    hidden.write_text(
        authoring_read_model.read_text().replace("name: schools\n", "name: hidden\n", 1), encoding="utf-8"
    )
    kb = MetricRAG(real_agent_config)
    row = {
        "name": "school_count",
        "semantic_model_name": "hidden",
        "subject_path": ["Hidden"],
        "description": "A projection from a different artifact",
        "yaml_path": str(hidden),
    }
    kb.upsert_batch([row])
    visible = authoring_read_model.relative_to(real_agent_config.project_root).as_posix()
    node = _authoring_read_node(real_agent_config, "configurable", "interactive", project_files=[visible])
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready")])
    try:
        await _run(node)
        get = await _call_authoring_tool(node, "get_metric", {"name": "school_count"})
        assert get["success"] == 1, get
        assert "Hidden" not in get["result"]
        listed = await _call_authoring_tool(node, "list_metrics", {})
        assert listed["success"] == 1, listed
        assert "school_count" in listed["result"]
        assert "Hidden" not in listed["result"]
        kb.upsert_batch(
            [
                {
                    **row,
                    "semantic_model_name": "schools",
                    "subject_path": ["Visible"],
                    "yaml_path": str(authoring_read_model),
                }
            ]
        )
        listed = await _call_authoring_tool(node, "list_metrics", {})
        assert "Visible" in listed["result"]

        authoring_read_model.unlink()
        empty = await _call_authoring_tool(node, "list_metrics", {})
        assert empty["success"] == 1
        assert empty["result"] == "no metrics"
        missing = await _call_authoring_tool(node, "query_metrics", {"metrics": ["school_count"]})
        assert missing["result"]["code"] == "no_semantic_model_files"
        assert missing["result"]["attempt"] == 1
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_authoring_repeat_tracker_resets_on_catalog_changes_and_new_turn(
    real_agent_config, authoring_read_model, mock_llm_create, caplog
):
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    missing = {"name": "unknown"}
    try:
        mock_llm_create.reset(responses=[MockLLMResponse(content="Ready")])
        await _run(node)
        with caplog.at_level("INFO", logger="datus.agent.semantic_authoring_session"):
            first = await _call_authoring_tool(node, "get_metric", missing)
            second = await _call_authoring_tool(node, "get_metric", missing)
        assert first["result"]["code"] == "unknown_metric"
        assert first["result"]["attempt"] == 1
        assert second["result"]["cause_code"] == "unknown_metric"
        assert second["result"]["attempt"] == 2
        assert second["result"]["repeat_blocked"] is True
        assert "First semantic authoring failure" in caplog.text
        assert "Blocked repeated semantic authoring failure" in caplog.text

        authoring_read_model.write_text(authoring_read_model.read_text() + "\n# Catalog revision\n", encoding="utf-8")
        after_edit = await _call_authoring_tool(node, "get_metric", missing)
        assert after_edit["result"]["attempt"] == 1
        mock_llm_create.reset(
            responses=[MockLLMResponse(tool_calls=[MockToolCall("get_metric", missing)], content="Still absent")]
        )
        await _run(node)
        assert mock_llm_create.tool_results[0]["output"]["result"]["attempt"] == 1
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["builtin", "configurable"])
async def test_authoring_read_failure_cap_rolls_back_draft_changes(
    real_agent_config, authoring_read_model, mock_llm_create, entrypoint
):
    node = _authoring_read_node(real_agent_config, entrypoint, "workflow")
    baseline = authoring_read_model.read_bytes()
    dataset = yaml.safe_load(baseline)["datasets"][0]
    dataset["description"] = "Pending draft edit"
    relative_path = authoring_read_model.relative_to(real_agent_config.project_root).as_posix()
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                tool_calls=[
                    MockToolCall("upsert_osi_datasets", {"path": relative_path, "datasets_json": [dataset]}),
                    *[MockToolCall("get_metric", {"name": "missing"}) for _ in range(8)],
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
        assert "Unknown metric" in final["response"]
        assert authoring_read_model.read_bytes() == baseline
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_authoring_out_of_scope_queries_stop_at_repeat_cap(
    real_agent_config, authoring_read_model, mock_llm_create
):
    MetricRAG(real_agent_config).upsert_batch(
        [
            {
                "name": "school_count",
                "semantic_model_name": "schools",
                "subject_path": ["Schools"],
                "yaml_path": str(authoring_read_model),
                "description": "School count",
            }
        ]
    )
    node = _authoring_read_node(real_agent_config, "configurable", "interactive", metrics="Schools")
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                tool_calls=[MockToolCall("query_metrics", {"metrics": ["unknown"]}) for _ in range(8)],
                content="Unused response",
            )
        ]
    )
    try:
        actions = await _run(node)
        results = [call["output"] for call in mock_llm_create.tool_results]
        assert [result["success"] for result in results] == [0, 0, 0, 0]
        failures = [result["result"] for result in results]
        assert [failure["attempt"] for failure in failures] == [1, 2, 3, 4]
        assert [failure["repeat_blocked"] for failure in failures] == [False, True, True, True]
        assert failures[0]["code"] == "metric_outside_scope"
        assert failures[-1]["cause_code"] == "metric_outside_scope"
        assert actions[-1].output["success"] is False
        assert "configured metric scope" in actions[-1].output["response"]
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["warehouse_timeout", "model_load_error"])
async def test_authoring_transient_query_failures_are_retried(
    real_agent_config, authoring_read_model, mock_llm_create, monkeypatch, failure
):
    from datus.tools.semantic_tools.dosi.errors import SemanticValidationException
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime
    from datus.tools.semantic_tools.models import SemanticValidationError

    original = DosiRuntime.query_metrics
    executions = []

    async def query(runtime, **kwargs):
        executions.append(kwargs)
        if len(executions) <= 5:
            if failure == "model_load_error":
                raise SemanticValidationException(
                    SemanticValidationError(code=failure, message="Semantic model temporarily unavailable")
                )
            raise TimeoutError("Warehouse temporarily unavailable")
        return await original(runtime, **kwargs)

    monkeypatch.setattr(DosiRuntime, "query_metrics", query)
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    mock_llm_create.reset(
        responses=[
            MockLLMResponse(
                tool_calls=[MockToolCall("query_metrics", {"metrics": ["school_count"]}) for _ in range(6)],
                content="The warehouse recovered",
            )
        ]
    )
    try:
        await _run(node)
        assert len(executions) == 6
        results = [call["output"] for call in mock_llm_create.tool_results]
        assert [result["success"] for result in results] == [0, 0, 0, 0, 0, 1], results[-1].get("error")
        if failure == "model_load_error":
            assert all(result["result"]["code"] == failure for result in results[:5])
        else:
            assert all(result["result"] is None for result in results[:5])
        assert node.result.response == "The warehouse recovered"
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_authoring_duplicate_metric_list_failure_is_blocked_until_catalog_changes(
    real_agent_config, authoring_read_model, mock_llm_create
):
    duplicate = authoring_read_model.with_name("duplicate.yml")
    duplicate.write_text(
        authoring_read_model.read_text().replace("name: schools\n", "name: duplicate\n", 1), encoding="utf-8"
    )
    node = _authoring_read_node(real_agent_config, "configurable", "interactive")
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready")])
    try:
        await _run(node)
        first = await _call_authoring_tool(node, "list_metrics", {})
        repeated = await _call_authoring_tool(node, "list_metrics", {})
        assert first["result"]["code"] == "ambiguous_semantic_catalog"
        assert repeated["result"]["cause_code"] == "ambiguous_semantic_catalog"
        assert repeated["result"]["repeat_blocked"] is True
        duplicate.unlink()
        visible = await _call_authoring_tool(node, "list_metrics", {})
        assert visible["success"] == 1, visible
        assert "school_count" in visible["result"]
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
        reads = {"get_metric", "query_metrics"}
        if entrypoint == "configurable":
            reads.add("list_metrics")
        assert set(mounted) & {"get_metric", "query_metrics", "list_metrics"} == reads
        for name in reads:
            assert "existing authorized models" in mounted[name]
            assert "reads only that target draft" in mounted[name]
            assert "In semantic authoring" not in standard[name]
        for name in ("validate_semantic", "verify_semantic_outputs"):
            assert "Supply semantic_model_file to resolve an existing model" in mounted[name]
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
        assert "configured metric scope" in denied["error"]
        kb.upsert_batch([{**row, "yaml_path": str(authoring_read_model)}])
        allowed = await _call_authoring_tool(node, "get_metric", {"name": "school_count"})
        assert allowed["success"] == 1, allowed
        assert "Schools" in allowed["result"]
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
        listed = await _call_authoring_tool(node, "list_metrics", {"path": ["Schools"]})
        queried = await _call_authoring_tool(node, "query_metrics", {"metrics": ["school_count"]})
        assert detail["success"] == 1, detail
        assert "Schools" in detail["result"]
        assert listed["success"] == 1, listed
        assert "school_count" in listed["result"]
        assert queried["success"] == 1, queried

        kb.upsert_batch([{**row, "yaml_path": str(outside_scope)}])
        denied = await _call_authoring_tool(node, "get_metric", metric)
        assert denied["success"] == 0, denied
        assert "configured metric scope" in denied["error"]
    finally:
        await node.aclose()


def test_authoring_repeat_failure_accepts_missing_planner_code(real_agent_config):
    from datus.tools.func_tool.base import FuncToolResult

    session = SemanticAuthoringSession(real_agent_config)
    key = ("semantic_tools.query_metrics", "{}", "catalog")
    failure = FuncToolResult(
        success=0, error="Planner rejected the metric", result={"error_type": "semantic_validation_error"}
    )
    first = session._record_failure(key, failure)
    repeated = session._record_failure(key, first)

    assert first.result["code"] == "semantic_validation_error"
    assert first.result["attempt"] == 1
    assert repeated.result["cause_code"] == "semantic_validation_error"
    assert repeated.result["repeat_blocked"] is True


@pytest.mark.asyncio
async def test_authoring_query_passes_bound_table_policy_despite_authorized_model_file(
    real_agent_config, authoring_read_model, mock_llm_create, monkeypatch
):
    from types import SimpleNamespace

    from datus.tools import policy_runtime
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime
    from datus.utils.exceptions import ErrorCode

    allowed_tables = ["main.satscores"]

    class TablePolicy:
        def validate_context(self, policy_context):
            return SimpleNamespace(allowed=True)

        def bind_read(self, *, read_context, policy_context):
            return SimpleNamespace(snapshot_json=json.dumps({"tables": allowed_tables}), context_json="{}")

    monkeypatch.setattr(
        policy_runtime,
        "collect_plugin_policy_runtime_factories",
        lambda active: {"table-scope": lambda _: TablePolicy()},
    )
    native_execute = DosiRuntime._execute_query

    async def execute(runtime, binding, engine, query, connection, policy_kwargs=None, *, identity=None):
        # Stand in for the native policy provider while using the real catalog and planner.
        if policy_kwargs:
            table = engine.datasets()[0]["source"]
            allowed = json.loads(policy_kwargs["policy"].snapshot_json)["tables"]
            if policy_kwargs["policy_required"] and table not in allowed:
                raise DatusException(ErrorCode.POLICY_DENIED, message=f"Source {table} is outside table scope")
        return await native_execute(runtime, binding, engine, query, connection, {}, identity=identity)

    monkeypatch.setattr(DosiRuntime, "_execute_query", execute)
    visible = authoring_read_model.relative_to(real_agent_config.project_root).as_posix()
    node = _authoring_read_node(real_agent_config, "configurable", "interactive", project_files=[visible])
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready")])
    try:
        await _run(node)
        listed = await _call_authoring_tool(node, "get_metric", {"name": "school_count"})
        assert listed["success"] == 1, listed
        denied = await _call_authoring_tool(node, "query_metrics", {"metrics": ["school_count"]})
        assert denied["success"] == 0
        assert "Source main.schools is outside table scope" in denied["error"]
        allowed_tables.append("main.schools")
        permitted = await _call_authoring_tool(node, "query_metrics", {"metrics": ["school_count"]})
        assert permitted["success"] == 1, permitted
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_authoring_query_in_flight_cannot_cache_exploration_under_new_target(
    real_agent_config, authoring_read_model, mock_llm_create, monkeypatch
):
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    original = DosiRuntime.query_metrics
    selections = []

    async def query(runtime, **kwargs):
        result = await original(runtime, **kwargs)
        if not selections:
            session = node.authoring_session
            session.list_existing_osi_semantic_models()
            selections.append(session.bind_osi_semantic_model_target(semantic_model_name="schools"))
        return result

    monkeypatch.setattr(DosiRuntime, "query_metrics", query)
    mock_llm_create.reset(responses=[MockLLMResponse(content="Ready")])
    try:
        await _run(node)
        args = {"metrics": ["school_count"], "page_size": 1}
        stale = await _call_authoring_tool(node, "query_metrics", args)
        assert selections[0].success == 1, selections[0].error
        assert stale["success"] == 0
        assert "target or metric scope changed" in stale["error"]
        current = await _call_authoring_tool(node, "query_metrics", args)
        assert current["success"] == 1, current
        rendered = parse_query_result_text(current["result"])
        page = await _call_authoring_tool(node, "query_metrics", {"result_id": rendered.result_id})
        assert page["success"] == 1, page
        assert parse_query_result_text(page["result"]).csv == rendered.csv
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


@pytest_asyncio.fixture
async def active_draft(real_agent_config, authoring_read_model, mock_llm_create):
    from datus.agent.semantic_authoring_draft import SemanticAuthoringDraft

    node = _authoring_read_node(real_agent_config, "configurable", "interactive")
    relative = authoring_read_model.relative_to(real_agent_config.project_root).as_posix()
    draft = node._semantic_draft = SemanticAuthoringDraft(node.execution_scope)
    try:
        model = draft.root / relative
        model.write_text(model.read_text() + "description: Draft only\n")
        yield node._get_semantic_authoring_session(), draft, model, relative
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_draft_validation_returns_public_path_but_binds_private_bytes(active_draft, authoring_read_model):
    session, draft, model, relative = active_draft
    result = session.semantic_tools.validate_semantic(semantic_model_file=relative, semantic_model_name="schools")
    assert result.success == 1, result.error
    evidence = session.generation_evidence
    assert evidence.semantic_artifact_validation_passed("schools", model, required_scope="all")
    assert not evidence.semantic_artifact_validation_passed("schools", authoring_read_model)
    revision = hashlib.sha256(model.read_bytes()).hexdigest()
    assert result.result["semantic_model_file_sha256"] == revision
    assert result.result["semantic_model_file"] == relative
    assert str(draft.root) not in result.model_dump_json()
    draft.publish({}, relative, revision)
    assert authoring_read_model.read_bytes() == model.read_bytes()
    draft.rollback()
    assert authoring_read_model.read_bytes() == draft.baseline[relative]
    model.write_text(model.read_text() + "# changed\n")
    assert not evidence.semantic_artifact_validation_passed("schools", model)


@pytest.mark.asyncio
@pytest.mark.parametrize("duplicate", ["model", "metric"])
async def test_draft_catalog_conflict_names_only_public_files(active_draft, duplicate):
    session, draft, model, relative = active_draft
    content = model.read_text()
    if duplicate == "metric":
        content = content.replace("name: schools", "name: duplicate", 1)
    model.with_name("duplicate.yml").write_text(content)
    result = session.semantic_tools.list_metrics()
    assert result.success == 0
    assert result.result["code"] == "ambiguous_semantic_catalog"
    assert relative in result.error
    assert "duplicate.yml" in result.error
    assert str(draft.root) not in result.model_dump_json()


@pytest.mark.asyncio
async def test_draft_validation_projects_paths_before_truncation(active_draft, monkeypatch):
    from datus.tools.semantic_tools.dosi import runtime

    session, draft, _, relative = active_draft

    def unreadable(path, *args, **kwargs):
        raise PermissionError(f"Cannot open {path}")

    monkeypatch.setattr(runtime, "open", unreadable, raising=False)
    result = session.semantic_tools.validate_semantic(semantic_model_file=relative, semantic_model_name="schools")
    assert result.success == 0
    assert relative in result.error
    assert f"Cannot open {relative}" in result.result["issues"][0]["message"]
    assert str(draft.root) not in result.model_dump_json()


@pytest.mark.asyncio
async def test_draft_model_load_error_uses_public_keys(active_draft):
    session, draft, model, relative = active_draft
    model.write_text(model.read_text().replace("version: 0.3.0.dev0", "version: invalid"))
    result = session.semantic_tools.query_metrics(metrics=["school_count"])
    assert result.success == 0
    assert result.result["code"] == "model_load_error"
    assert list(result.result["detail"]["model_errors"]) == [relative]
    assert str(draft.root) not in result.model_dump_json()


@pytest.mark.asyncio
async def test_draft_query_diagnostics_leave_sql_intact(active_draft, monkeypatch):
    from datus.tools.semantic_tools.dosi.errors import SemanticValidationException
    from datus.tools.semantic_tools.dosi.runtime import DosiRuntime
    from datus.tools.semantic_tools.models import SemanticValidationError

    session, draft, model, relative = active_draft
    condition = "label = '/tmp/datus-semantic-draft-unrelated/subject/test'"

    async def reject(*args, **kwargs):
        raise SemanticValidationException(
            SemanticValidationError(
                code="invalid_metric",
                message=f"{model}: cannot compile",
                detail={"model_path": str(model)},
                condition=condition,
            )
        )

    monkeypatch.setattr(DosiRuntime, "query_metrics", reject)
    result = session.semantic_tools.query_metrics(metrics=["school_count"])
    assert result.success == 0
    assert result.result["detail"]["model_path"] == relative
    assert result.result["condition"] == condition
    assert result.error == f"{relative}: cannot compile"
    assert str(draft.root) not in result.model_dump_json()


@pytest.mark.parametrize("sibling", [False, True])
def test_deleting_warmed_model_reads_the_remaining_live_catalog(
    real_agent_config, authoring_read_model, mock_llm_create, sibling
):
    from datus.api.services.semantic_model_diff import SemanticModelSnapshot, semantic_model_paths
    from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus

    target = authoring_read_model
    other = target.with_name("other.yaml")
    if sibling:
        other.write_text(target.read_text().replace("school_count", "other_count").replace("schools", "other"))
        original = other.read_bytes()
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    session = node.authoring_session
    root = Path(real_agent_config.project_root)
    before = SemanticModelSnapshot.capture(root)
    public = target.relative_to(root).as_posix()
    assert session.list_existing_osi_semantic_models().result["count"] == 1 + int(sibling)
    session.osi_target_tools.resolve_target(public)
    query = node.semantic_tools.query_metrics(metrics=["school_count"])
    assert query.success == 1, query.error
    result_id = parse_query_result_text(query.result).result_id
    assert node.semantic_tools.get_cached_query_metrics_result(result_id)["columns"] == ["school_count"]

    deletion = node.semantic_model_editing_tools.delete_osi_semantic_model(public)
    assert deletion.success == 1, deletion.error
    assert deletion.result["semantic_model_name"] == "schools"
    assert deletion.result["deleted_metrics"] == ["school_count"]
    assert deletion.result["deleted"] is True
    assert not target.exists()
    assert session.list_existing_osi_semantic_models().result["bound_target"] is None
    action = ActionHistory(
        action_id="complete_delete",
        role=ActionRole.TOOL,
        action_type="delete_osi_semantic_model",
        output=deletion.model_dump(),
        status=ActionStatus.SUCCESS,
    )
    assert before.changes(semantic_model_paths(action, root)) == [
        {"filePath": public, "changeType": "deleted", "oldText": before.files[public], "newText": None}
    ]
    assert not node.semantic_tools.query_metrics(result_id=result_id).success
    missing = node.semantic_tools.get_metric("school_count")
    assert not missing.success
    assert missing.result["code"] == ("unknown_metric" if sibling else "no_semantic_model_files")
    assert (
        node.semantic_tools.get_metric("school_count", datasource="other").result["code"]
        == "semantic_model_datasource_mismatch"
    )
    if sibling:
        assert node.semantic_tools.get_metric("other_count").success == 1
        assert other.read_bytes() == original
    else:
        assert not other.exists()
        assert node.semantic_tools.get_metric("other_count").result["code"] == "no_semantic_model_files"
    assert session.rollback()
    assert node.semantic_tools.get_metric("school_count").success == 1
    assert session.list_existing_osi_semantic_models().result["bound_target"]["semantic_model_name"] == "schools"


def test_deletion_is_terminal_until_next_turn(real_agent_config, authoring_read_model, mock_llm_create):
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    target = str(authoring_read_model)
    editor = node.semantic_model_editing_tools
    assert editor.delete_osi_semantic_model(target).success == 1
    session = node.authoring_session
    deleted = session.snapshot()
    assert deleted["deleted"] and deleted["document"] is None and deleted["artifact_sha256"] == "<deleted>"
    assert session.prepare_artifact() == session.validate_artifact() == deleted
    assert not editor.delete_osi_semantic_model(target).success
    dataset = {"name": "schools", "source": "main.schools", "fields": []}
    assert not editor.upsert_osi_datasets(target, [dataset], create_model_name="schools").success
    assert not node.filesystem_func_tool.edit_file(target, "schools", "other").success
    assert not session.bind_osi_semantic_model_target("other.yaml").success
    assert not session.plan_osi_semantic_model_target("other").success
    assert not node.semantic_plan_file_tool.write_semantic_model_plan_file("schools", {"summary": "Plan"}).success
    assert "deleted" in node.semantic_tools.validate_semantic(semantic_model_file=target).error
    check = {
        "name": "Count",
        "metric": "school_count",
        "reference_sql": "SELECT COUNT(*) AS n FROM schools",
        "reference_column": "n",
    }
    assert "deleted" in node.semantic_verification_tools.verify_semantic_outputs([check], target).error
    assert not authoring_read_model.exists()
    assert session.submit_semantic_delivery("generated", "Removed schools.").success == 1
    assert session.delivery_submission["status"] == "generated"
    assert session.rollback()
    assert not editor.delete_osi_semantic_model(target).success
    session.begin_turn()
    assert editor.delete_osi_semantic_model(target).success == 1


@pytest.mark.parametrize("obstacle", ["created", "accepted", "datasets", "cancelled"])
def test_deletion_requires_eligible_turn(real_agent_config, authoring_read_model, mock_llm_create, obstacle):
    node = SemanticModelingAgenticNode(
        real_agent_config, authoring_scope="datasets" if obstacle == "datasets" else "full"
    )
    editor = node.semantic_model_editing_tools
    target = authoring_read_model
    if obstacle == "created":
        target = target.with_name("fresh.yml")
        result = editor.upsert_osi_datasets(
            str(target), [{"name": "fresh", "source": "main.schools", "fields": []}], create_model_name="fresh"
        )
        assert result.success == 1, result.error
    elif obstacle == "accepted":
        result = node.semantic_plan_file_tool.write_semantic_model_plan_file(
            "schools", {"summary": "Keep schools"}, semantic_model_file=str(target)
        )
        assert result.success == 1, result.error
    elif obstacle == "cancelled":
        node.semantic_plan_file_tool.cancel_turn()
    original = target.read_bytes()
    assert not editor.delete_osi_semantic_model(str(target)).success
    assert target.read_bytes() == original
    assert not node.osi_target_state.artifact_deleted


@pytest.mark.asyncio
async def test_configurable_and_private_draft_cannot_delete_model(
    real_agent_config, authoring_read_model, mock_llm_create, plugin_env
):
    node = _plugin_node(real_agent_config, plugin_env)
    original = authoring_read_model.read_bytes()
    try:
        for private in (False, True):
            if private:
                await node._begin_semantic_draft()
            session = node._get_semantic_authoring_session()
            target = Path(session.agent_config.project_root) / authoring_read_model.relative_to(
                real_agent_config.project_root
            )
            assert not session.semantic_model_editing_tools.delete_osi_semantic_model(str(target)).success
            assert target.read_bytes() == original
            assert session.osi_target_state.selected is None
        assert authoring_read_model.read_bytes() == original
    finally:
        await node.aclose()


@pytest.mark.parametrize("hidden", [False, True])
def test_deletion_blocker_preserves_model_and_ontology_inventory(
    real_agent_config, authoring_read_model, mock_llm_create, hidden
):
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    target = authoring_read_model
    directory = real_agent_config.path_manager.ontology_dir
    directory.mkdir(exist_ok=True)
    mapping = directory / "restricted.yml"
    mapping.write_text("semantic_model_ref: {name: schools}\nconcept_mappings: []\nontology_ref: {name: business}")
    invalid = directory / "broken.yaml"
    invalid.write_text("ontology: [")
    if hidden:
        node.semantic_model_workspace.path_allowed = lambda path: path not in {mapping, invalid}
    original = target.read_bytes()
    tracked = [target, mapping, invalid, directory, target.parent]
    before = [path.stat().st_mtime_ns for path in tracked]
    result = node.semantic_model_editing_tools.delete_osi_semantic_model(str(target))
    assert not result.success and not result.result["deleted"]
    assert result.result["code"] == "semantic_model_referenced_by_ontology"
    assert result.result["referencing_documents"] == ([] if hidden else ["subject/ontology/restricted.yml"])
    assert result.result["unreadable_documents"] == ([] if hidden else ["subject/ontology/broken.yaml"])
    assert ("subject/ontology/broken.yaml" in result.error) is not hidden
    assert ("subject/ontology/restricted.yml" in result.error) is not hidden
    assert ("outside the allowed scope" in result.error) is hidden
    assert (invalid.name in result.model_dump_json()) is not hidden
    assert (mapping.name in result.model_dump_json()) is not hidden
    assert node.osi_target_state.selected is None
    assert not node.osi_target_state.artifact_snapshot_path
    assert target.read_bytes() == original
    assert before == [path.stat().st_mtime_ns for path in tracked]
    assert list(target.parent.glob("*.dosi.lock")) == []


def test_malformed_legacy_model_deletion_respects_nested_name(real_agent_config, authoring_read_model, mock_llm_create):
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    target = authoring_read_model
    original = b"version: 0.2.0.dev0\nsemantic_model: {name: legacy_sales, datasets: []}\n"
    target.write_bytes(original)
    mapping = real_agent_config.path_manager.ontology_dir / "business.yml"
    mapping.parent.mkdir(exist_ok=True)
    mapping.write_text("semantic_model_ref: {name: legacy_sales}\nconcept_mappings: []\nontology_ref: {name: business}")
    delete = node.semantic_model_editing_tools.delete_osi_semantic_model
    blocked = delete(str(target))
    assert blocked.success == 0
    assert blocked.result["referencing_documents"] == ["subject/ontology/business.yml"]
    assert "subject/ontology/business.yml" in blocked.error
    assert target.read_bytes() == original
    assert node.osi_target_state.selected is None

    mapping.write_text(mapping.read_text().replace("legacy_sales", "unrelated"))
    deleted = delete(str(target))
    assert deleted.success == 1, deleted.error
    assert deleted.result["semantic_model_name"] == "legacy_sales"
    assert not target.exists()
    assert node.authoring_session.finalize() == target.relative_to(real_agent_config.project_root).as_posix()


def test_late_reference_aborts_deletion_before_pruning(real_agent_config, authoring_read_model, mock_llm_create):
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    target = authoring_read_model
    original = target.read_bytes()
    assert node.semantic_model_editing_tools.delete_osi_semantic_model(str(target)).success == 1
    directory = real_agent_config.path_manager.ontology_dir
    directory.mkdir(exist_ok=True)
    (directory / "late.yml").write_text(
        "semantic_model_ref: {name: schools}\nconcept_mappings: []\nontology_ref: {name: business}"
    )
    with pytest.raises(RuntimeError, match="Ontology"):
        node.authoring_session.finalize()
    assert not node.authoring_session.kb_sync_attempted
    assert node.authoring_session.rollback()
    assert target.read_bytes() == original


@pytest.mark.parametrize("symlink", [False, True])
def test_deletion_rollback_preserves_concurrent_recreation(
    real_agent_config, authoring_read_model, mock_llm_create, symlink
):
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    target = authoring_read_model
    assert node.semantic_model_editing_tools.delete_osi_semantic_model(str(target)).success == 1
    assert node.authoring_session.submit_semantic_delivery("generated", "Deleted schools.").success == 1
    destination = target.parent / "absent/new.yml"
    if symlink:
        target.symlink_to(destination)
    else:
        target.write_text("name: replacement")
    assert node.authoring_session.delivery_state() == {"delivery": None, "delivery_stale": True}
    assert node.authoring_session.submit_semantic_delivery("generated", "Deleted schools.").success == 0
    with pytest.raises(RuntimeError, match="recreated"):
        node.authoring_session.finalize()
    with pytest.raises(RuntimeError, match="recreated"):
        node.authoring_session.rollback()
    if symlink:
        assert target.readlink() == destination and not destination.parent.exists()
    else:
        assert target.read_text() == "name: replacement"


@pytest.mark.asyncio
@pytest.mark.parametrize("submit", [True, False])
async def test_model_deletion_stream_delivery_or_rollback(
    real_agent_config, authoring_read_model, mock_llm_create, submit
):
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    target = authoring_read_model
    original = target.read_bytes()
    target.chmod(0o640)
    responses = [MockLLMResponse(tool_calls=[MockToolCall("delete_osi_semantic_model", {"path": str(target)})])]
    if submit:
        responses.append(
            MockLLMResponse(
                tool_calls=[
                    MockToolCall("submit_semantic_delivery", {"status": "generated", "output": "Removed schools."})
                ]
            )
        )
    responses.extend([MockLLMResponse(content="Removed schools."), MockLLMResponse(content="Removed schools.")])
    mock_llm_create.reset(responses=responses)
    try:
        await _run(node)
        assert mock_llm_create.tool_results[0]["output"]["result"]["deleted"]
        assert node.result.success is submit
        if submit:
            assert node.result.status == "generated"
            assert node.result.semantic_models == node.result.business_validation == []
            assert not target.exists()
            assert node.authoring_session.kb_sync_attempted
            assert not node.osi_target_state.artifact_snapshot_path
        else:
            assert target.read_bytes() == original
            assert target.stat().st_mode & 0o777 == 0o640
    finally:
        await node.aclose()


@pytest.mark.asyncio
async def test_plan_cancellation_restores_pre_edit_bytes_and_mode(
    real_agent_config, authoring_read_model, mock_llm_create
):
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    target = authoring_read_model
    target.chmod(0o600)
    original = target.read_bytes()
    try:
        edit = node.filesystem_func_tool.edit_file(str(target), "name: school_count", "name: new_count")
        assert edit.success == 1, edit.error
        target.chmod(0o644)
        assert node.semantic_model_editing_tools.delete_osi_semantic_model(str(target)).success == 1
        node.semantic_plan_file_tool.cancel_turn()
        await node.cancel_semantic_authoring()
        assert target.read_bytes() == original
        assert target.stat().st_mode & 0o777 == 0o600
        assert not node.osi_target_state.artifact_deleted
    finally:
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.timeout(20)
@pytest.mark.parametrize("cancel_again", [False, True])
async def test_stream_cancellation_drains_deletion_after_unlink(
    real_agent_config, authoring_read_model, mock_llm_create, monkeypatch, cancel_again
):
    import asyncio
    from threading import Event

    from datus.agent.node.semantic_authoring import _semantic_authoring_lock

    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    target = authoring_read_model
    original = target.read_bytes()
    unlinked, release, closing = Event(), Event(), Event()
    notify = node.semantic_model_workspace.notify_deletion
    condition = node.authoring_session._turn_condition
    wait_for = condition.wait_for
    guard = _semantic_authoring_lock(node.agent_config)
    rollback = node.authoring_session.rollback
    restored_under_guard = []

    def observe_rollback():
        restored = rollback()
        restored_under_guard.append(restored and guard.locked())
        return restored

    def delayed_notification(path):
        unlinked.set()
        assert release.wait(10)
        notify(path)

    def observe_drain(predicate):
        closing.set()
        return wait_for(predicate)

    async def stream(**kwargs):
        await _call_authoring_tool(node, "delete_osi_semantic_model", {"path": str(target)})
        yield

    monkeypatch.setattr(node.semantic_model_workspace, "notify_deletion", delayed_notification)
    monkeypatch.setattr(node.authoring_session, "rollback", observe_rollback)
    monkeypatch.setattr(condition, "wait_for", observe_drain)
    monkeypatch.setattr(mock_llm_create, "generate_with_tools_stream", stream)
    task = asyncio.create_task(_run(node))
    try:
        assert await asyncio.to_thread(unlinked.wait, 5)
        assert not target.exists()
        task.cancel()
        assert await asyncio.to_thread(closing.wait, 5)
        if cancel_again:
            task.cancel()
            await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert restored_under_guard == [True]
        assert not guard.locked()
        assert target.read_bytes() == original
        assert not node.osi_target_state.artifact_deleted
        assert not node.semantic_model_editing_tools.delete_osi_semantic_model(str(target)).success
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await node.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("delete", [True, False])
async def test_stream_logs_failed_restore_only_for_pending_snapshot(
    real_agent_config, authoring_read_model, mock_llm_create, monkeypatch, delete
):
    from datus.agent.node import semantic_authoring_agentic_node
    from datus.agent.node.agentic_node import AgenticNode
    from datus.tools.func_tool import semantic_model_workspace

    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    target = authoring_read_model

    async def interrupted_stream(self, action_history_manager):
        if delete:
            self.semantic_model_editing_tools.delete_osi_semantic_model(str(target))
        yield None
        raise RuntimeError("Interrupted stream")

    error = Mock()
    monkeypatch.setattr(AgenticNode, "execute_stream", interrupted_stream)
    monkeypatch.setattr(semantic_authoring_agentic_node.logger, "error", error)
    monkeypatch.setattr(semantic_model_workspace, "atomic_write_bytes", Mock(side_effect=OSError("disk full")))
    try:
        with pytest.raises(RuntimeError, match="Interrupted stream"):
            await _run(node)
        assert target.exists() is not delete
        assert node.osi_target_state.artifact_snapshot_path == (str(target.resolve()) if delete else "")
        assert error.called is delete
    finally:
        await node.aclose()


def test_whole_model_delete_rejects_non_models_before_binding(
    real_agent_config, authoring_read_model, mock_llm_create, tmp_path
):
    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    target = authoring_read_model
    directory = target.parent
    other = directory.parent / "other/model.yml"
    metrics = directory / "metrics/item.yml"
    outside = tmp_path / "outside.yaml"
    inline = real_agent_config.path_manager.ontology_dir / "inline.yaml"
    for candidate in [other, metrics, outside, inline]:
        candidate.parent.mkdir(exist_ok=True, parents=True)
        candidate.write_text("name: other\ndatasets: []")
    inline.write_text("semantic_model_ref: {document: {datasets: []}}\nontology_ref: {name: o}\nconcept_mappings: []")
    alias = directory / "alias.yml"
    alias.symlink_to(target)
    escaped = directory / "escape.yaml"
    escaped.symlink_to(other)
    delete = node.semantic_model_editing_tools.delete_osi_semantic_model
    assert delete(str(inline)).result["code"] == "semantic_model_inline_in_mapping"
    inline.unlink()
    for path in ["", directory, other, metrics, outside, alias, escaped]:
        assert not delete(str(path)).success
    for body in ["ontology: []", "concept_mappings: []", "ontology_ref: broken", "semantic_model_ref: {}"]:
        target.write_text(body)
        assert not delete(str(target)).success
        assert target.read_text() == body
    assert node.osi_target_state.selected is None
    assert not (directory / "absent").exists()
    assert not delete(str(directory / "absent/missing.yml")).success
    assert not (directory / "absent").exists()


def test_whole_model_delete_rechecks_inspected_bytes_before_binding(
    real_agent_config, authoring_read_model, mock_llm_create, monkeypatch
):
    from datus.agent.node import semantic_authoring

    node = _authoring_read_node(real_agent_config, "builtin", "interactive")
    target = authoring_read_model
    inspect = semantic_authoring.find_semantic_model_references

    def concurrent_edit(*args, **kwargs):
        result = inspect(*args, **kwargs)
        target.write_text("name: changed\ndatasets: []")
        return result

    monkeypatch.setattr(semantic_authoring, "find_semantic_model_references", concurrent_edit)
    result = node.semantic_model_editing_tools.delete_osi_semantic_model(str(target))
    assert not result.success and "changed" in result.error
    assert target.read_text() == "name: changed\ndatasets: []"
    assert node.osi_target_state.selected is None
