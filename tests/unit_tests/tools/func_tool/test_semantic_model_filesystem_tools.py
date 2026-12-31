# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import yaml
from agents import Agent, RunConfig, Runner, SQLiteSession
from agents.items import ModelResponse, ToolCallOutputItem
from agents.models.interface import Model
from agents.usage import Usage
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

from datus.storage.semantic_model.artifact_file import semantic_artifact_lock
from datus.tools.func_tool.generation_evidence import GenerationEvidence
from datus.tools.func_tool.osi_target_tools import OsiSemanticModelTargetState
from datus.tools.func_tool.semantic_model_editing_tools import SemanticModelEditingTools
from datus.tools.func_tool.semantic_model_filesystem_tools import (
    SemanticModelFilesystemTools,
)
from datus.tools.func_tool.semantic_model_workspace import SemanticModelWorkspace
from datus.tools.semantic_tools.dosi.engine import datus_extension_version


def _osi_metric(name, expression):
    return {
        "name": name,
        "description": f"Definition for {name}",
        "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": expression}]},
    }


def _bound_state(target, name="sales"):
    state = OsiSemanticModelTargetState()
    state.select(
        {
            "semantic_model_name": name,
            "semantic_model_file": f"subject/semantic_models/warehouse/{target.name}",
            "absolute_path": str(target.resolve()),
            "artifact_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        },
        mode="bound",
    )
    return state


def _planned_state(target, name="sales"):
    state = OsiSemanticModelTargetState()
    state.select(
        {
            "semantic_model_name": name,
            "semantic_model_file": f"subject/semantic_models/warehouse/{target.name}",
            "absolute_path": str(target.resolve()),
            "artifact_sha256": "",
        },
        mode="planned",
    )
    return state


@pytest.fixture
def identity_tool(tmp_path, osi_schema_validator):
    def create(metrics):
        target = tmp_path / "sales.yml"
        target.write_text(
            yaml.safe_dump(
                {
                    "version": "0.3.0.dev0",
                    "name": "sales",
                    "datasets": [{"name": "orders", "source": "orders"}],
                    "metrics": metrics,
                },
                sort_keys=False,
            )
        )
        state = _bound_state(target)
        evidence = GenerationEvidence()

        def on_mutation(path):
            evidence.record_artifact_mutation(path)
            state.record_selected_write()

        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=state,
            mutation_guard=state.require_selected_path,
            mutation_callback=on_mutation,
            generation_evidence=evidence,
        )
        return tool, target, state, evidence

    return create


def test_edit_file_rejects_selected_model_rename_and_preserves_editability(identity_tool):
    tool, target, state, _ = identity_tool([])
    before = target.read_bytes()

    rejected = tool.edit_file(str(target), "name: sales\n", "name: Sales\n")

    assert rejected.success == 0
    assert "must remain 'sales'" in rejected.error
    assert rejected.result["written"] is False
    assert target.read_bytes() == before
    state.require_selected_revision(target)

    accepted = tool.edit_file(str(target), "name: sales\n", "name: sales\ndescription: Sales operations\n")

    assert accepted.success == 1, accepted.error
    assert yaml.safe_load(target.read_text())["description"] == "Sales operations"
    state.require_selected_revision(target)


@pytest.mark.asyncio
@pytest.mark.parametrize("encoded", [False, True])
@pytest.mark.parametrize(
    "name,parameter,objects",
    [
        (
            "upsert_osi_metrics",
            "metrics_json",
            [{**_osi_metric("revenue", "SUM(orders.amount)"), "datatype": "Decimal", "ai_context": None}],
        ),
        (
            "upsert_osi_datasets",
            "datasets_json",
            [
                {
                    "name": "orders",
                    "source": "SELECT amount, id FROM analytics.orders",
                    "description": None,
                    "unique_keys": [["id", "amount"]],
                    "ai_context": {"vendor_context": ["sales"]},
                    "nonportable_extensions": [{"vendor_name": "Example", "data": {"note": "source note"}}],
                    "fields": [
                        {
                            "name": "amount",
                            "expression": {"sql": "amount"},
                            "label": None,
                            "datatype": None,
                            "dimension": {"is_time": False},
                        }
                    ],
                }
            ],
        ),
    ],
)
async def test_write_tool_schema_and_invocation_accept_structured_arrays(
    identity_tool, name, parameter, objects, encoded
):
    tool, target, _, _ = identity_tool([])
    exposed = next(t for t in SemanticModelEditingTools(tool.workspace).available_tools() if t.name == name)
    schema = exposed.params_json_schema
    array_schema = schema["properties"][parameter]
    assert array_schema["type"] == "array"
    assert "anyOf" not in array_schema
    item_ref = array_schema["items"]["$ref"]
    item_schema = schema["$defs"][item_ref.removeprefix("#/$defs/")]
    expected_required = {"name", "source"} if parameter == "datasets_json" else {"name"}
    assert set(item_schema["required"]) == expected_required
    assert all(shape["additionalProperties"] is False for shape in schema["$defs"].values())
    ext_ref = item_schema["properties"]["nonportable_extensions"]["items"]["$ref"]
    assert schema["$defs"][ext_ref.removeprefix("#/$defs/")]["properties"]["data"]["type"] == "object"
    payload = json.dumps(objects) if encoded else objects
    result = await exposed.on_invoke_tool(None, json.dumps({"path": str(target), parameter: payload}))
    assert result["success"] == 1, result
    collection = parameter.removesuffix("_json")
    stored = yaml.safe_load(target.read_bytes())[collection][0]
    extensions = stored.pop("nonportable_extensions")
    assert stored == {key: value for key, value in objects[0].items() if key != "nonportable_extensions"}
    assert [ext for ext in extensions if ext["vendor_name"] != "DATUS"] == objects[0].get("nonportable_extensions", [])
    before_retry = target.read_bytes()
    retry = await exposed.on_invoke_tool(None, json.dumps({"path": str(target), parameter: payload}))
    assert retry["result"]["unchanged"] == [stored["name"]]
    assert target.read_bytes() == before_retry


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameter,valid,invalid,path,error_type",
    [
        ("datasets_json", {"name": "a", "source": "a"}, {"action": "create"}, "action", "extra_forbidden"),
        ("metrics_json", _osi_metric("a", "COUNT(*)"), {"reason": "requested"}, "reason", "extra_forbidden"),
        (
            "metrics_json",
            _osi_metric("a", "COUNT(*)"),
            {"nonportable_extensions": [{"vendor_name": "Example", "data": "{}"}]},
            "nonportable_extensions.0.data",
            "dict_type",
        ),
    ],
)
async def test_invalid_later_upsert_item_preserves_file(identity_tool, parameter, valid, invalid, path, error_type):
    tool, target, state, _ = identity_tool([])
    before = target.read_bytes()
    name = "upsert_osi_" + parameter.removesuffix("_json")
    exposed = next(t for t in SemanticModelEditingTools(tool.workspace).available_tools() if t.name == name)
    batch = [valid, {**valid, "name": "b", **invalid}]
    result = await exposed.on_invoke_tool(None, json.dumps({"path": str(target), parameter: batch}))
    assert result["success"] == 0
    errors = [(error["parameter"], error["type"]) for error in result["result"]["argument_errors"]]
    assert errors == [(f"{parameter}.1.{path}", error_type)]
    assert target.read_bytes() == before
    state.require_selected_revision(target)


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize(
    "name,parameter,payload,duplicate_key",
    [
        (
            "upsert_osi_datasets",
            "datasets_json",
            '[{"name":"orders","source":"orders","source":"analytics.orders"}]',
            "source",
        ),
        (
            "upsert_osi_metrics",
            "metrics_json",
            '[{"name":"revenue","description":"Revenue","expression":{"dialects":'
            '[{"dialect":"ANSI_SQL","expression":"SUM(orders.amount)","expression":"COUNT(*)"}]}}]',
            "expression",
        ),
    ],
)
async def test_encoded_upserts_reject_duplicate_keys_without_mutating(
    identity_tool, wrapped, name, parameter, payload, duplicate_key
):
    tool, target, state, _ = identity_tool([])
    before = target.read_bytes()
    arguments = {"path": str(target), parameter: payload}

    if wrapped:
        exposed = next(t for t in SemanticModelEditingTools(tool.workspace).available_tools() if t.name == name)
        result = await exposed.on_invoke_tool(None, json.dumps(arguments))
    else:
        result = getattr(SemanticModelEditingTools(tool.workspace), name)(**arguments).model_dump()

    assert result["success"] == 0
    assert f"Duplicate JSON key {duplicate_key!r}" in result["error"]
    assert target.read_bytes() == before
    state.require_selected_revision(target)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name,parameter,objects",
    [
        ("upsert_osi_metrics", "metrics_json", [_osi_metric("revenue", "SUM(orders.amount)")]),
        ("upsert_osi_datasets", "datasets_json", [{"name": "orders", "source": "analytics.orders"}]),
    ],
)
async def test_runner_replays_rejected_encoded_content_and_executes_corrected_retry(
    identity_tool, name, parameter, objects
):
    """Invalid JSON inside a string is a tool error, not malformed SDK replay JSON."""
    tool, target, _, _ = identity_tool([])
    before = target.read_bytes()
    rejected = '[{"name":"discarded",' + json.dumps(objects[0])[1:] + "]"
    raw_args = json.dumps({"path": str(target), parameter: rejected})

    class SequenceModel(Model):
        turn = 0

        async def get_response(self, system_instructions, input, *_args, **_kwargs):
            self.turn += 1
            if self.turn == 1:
                output = [ResponseFunctionToolCall(arguments=raw_args, call_id="bad", name=name, type="function_call")]
            elif self.turn == 2:
                call = next(item for item in input if item.get("type") == "function_call")
                assert json.loads(call["arguments"]) == {}
                feedback = next(item for item in input if item.get("type") == "function_call_output")
                assert "Duplicate JSON key 'name'" in feedback["output"]
                assert target.read_bytes() == before
                output = [
                    ResponseFunctionToolCall(
                        arguments=json.dumps({"path": str(target), parameter: json.dumps(objects)}),
                        call_id="retry",
                        name=name,
                        type="function_call",
                    )
                ]
            else:
                output = [
                    ResponseOutputMessage(
                        id="done",
                        content=[ResponseOutputText(annotations=[], text="done", type="output_text")],
                        role="assistant",
                        status="completed",
                        type="message",
                    )
                ]
            return ModelResponse(output=output, usage=Usage(), response_id=None)

        async def stream_response(self, *_args, **_kwargs):
            if False:
                yield None

    session = SQLiteSession("encoded-upsert-retry", ":memory:")
    try:
        exposed = next(t for t in SemanticModelEditingTools(tool.workspace).available_tools() if t.name == name)
        result = await Runner.run(
            Agent(name="test", model=SequenceModel(), tools=[exposed]),
            input="update the model",
            session=session,
            max_turns=3,
            run_config=RunConfig(tracing_disabled=True),
        )
        assert result.final_output == "done"
        outputs = [item.output for item in result.new_items if isinstance(item, ToolCallOutputItem)]
        assert [item["success"] for item in outputs] == [0, 1]
        assert target.read_bytes() != before
        calls = [item for item in await session.get_items() if item.get("type") == "function_call"]
        assert len(calls) == 2
        assert json.loads(calls[0]["arguments"]) == {}
        assert json.loads(calls[1]["arguments"])[parameter] == objects
    finally:
        session.close()


@pytest.mark.asyncio
async def test_metric_upsert_assigns_and_preserves_host_uid(identity_tool):
    from datus.tools.semantic_tools.metric_identity import metric_uid

    tool, target, state, _ = identity_tool([])
    metric = _osi_metric("revenue", "SUM(orders.amount)")
    assert SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(str(target), json.dumps([metric])).success == 1
    authored = yaml.safe_load(target.read_bytes())["metrics"][0]
    uid = metric_uid(authored)
    assert len(uid) == 24
    first_content = target.read_bytes()
    repeated = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(str(target), json.dumps([metric]))
    assert repeated.result["unchanged"] == ["revenue"]
    assert target.read_bytes() == first_content
    metric["description"] = "Updated definition"
    metric["nonportable_extensions"] = [{"vendor_name": "DATUS", "data": {"uid": "model-mistake", "unit": "USD"}}]
    exposed = next(
        t for t in SemanticModelEditingTools(tool.workspace).available_tools() if t.name == "upsert_osi_metrics"
    )
    result = await exposed.on_invoke_tool(None, json.dumps({"path": str(target), "metrics_json": [metric]}))
    assert result["success"] == 1, result
    updated = yaml.safe_load(target.read_bytes())["metrics"][0]
    assert metric_uid(updated) == uid
    assert updated["nonportable_extensions"][0]["data"]["unit"] == "USD"
    assert updated["description"] == "Updated definition"
    state.require_selected_revision(target)


@pytest.mark.parametrize("operation", ["upsert", "edit"])
def test_cross_file_metric_collision_rejects_the_candidate(identity_tool, operation):
    tool, target, _, _ = identity_tool([])
    tool.workspace.agent_config = SimpleNamespace(
        current_datasource="warehouse",
        path_manager=SimpleNamespace(semantic_model_path=lambda _: target.parent),
    )
    original = target.read_text()
    metric = _osi_metric("peer_revenue", "SUM(orders.amount)")
    private_dir = target.parent / "nested"
    private_dir.mkdir()
    (private_dir / "private.yml").write_text(
        yaml.safe_dump({**yaml.safe_load(original), "name": "peer", "metrics": [metric]})
    )

    if operation == "upsert":
        result = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(str(target), [metric])
    else:
        result = tool.edit_file(str(target), "metrics: []", yaml.safe_dump({"metrics": [metric]}).strip())

    assert result.success == 0
    assert result.result["written"] is False
    assert f"duplicate_metric: {metric['name']!r} conflicts with another artifact in this datasource" in result.error
    assert str(private_dir) not in result.error
    assert "private.yml" not in result.error
    assert target.read_text() == original


def test_update_keeps_existing_metric_despite_unrelated_sibling_conflicts(identity_tool):
    metric = _osi_metric("revenue", "SUM(orders.amount)")
    tool, target, _, _ = identity_tool([metric])
    tool.workspace.agent_config = SimpleNamespace(
        current_datasource="warehouse",
        path_manager=SimpleNamespace(semantic_model_path=lambda _: target.parent),
    )
    sibling = {
        **yaml.safe_load(target.read_text()),
        "name": "peer",
        "metrics": [_osi_metric("peer_revenue", "SUM(orders.amount)")],
    }
    for name in ("a.yml", "b.yml"):
        (target.parent / name).write_text(yaml.safe_dump(sibling))

    result = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(
        str(target), [{**metric, "description": "Updated definition"}]
    )

    assert result.success == 1
    assert result.result["updated"] == ["revenue"]
    assert yaml.safe_load(target.read_text())["metrics"][0]["description"] == "Updated definition"


def test_first_dataset_upsert_rechecks_model_name_after_planning(tmp_path, osi_schema_validator):
    directory = tmp_path / "subject/semantic_models/warehouse"
    directory.mkdir(parents=True)
    target = directory / "sales.yml"
    state = _planned_state(target)
    tool = SemanticModelFilesystemTools(
        root_path=str(tmp_path),
        current_node="semantic_modeling",
        mutation_guard=state.require_planned_path,
        osi_target_state=state,
    )
    tool.workspace.agent_config = SimpleNamespace(project_root=tmp_path, current_datasource="warehouse")
    (directory / "private.yml").write_text("version: 0.3.0.dev0\nname: sales\ndatasets: []\n")

    result = SemanticModelEditingTools(tool.workspace).upsert_osi_datasets(
        str(target),
        [{"name": "orders", "source": "orders"}],
        create_model_name="sales",
    )

    assert result.success == 0
    assert result.result["written"] is False
    assert "duplicate_semantic_model: 'sales' conflicts with another artifact in this datasource" in result.error
    assert "private.yml" not in result.error
    assert not target.exists()


def test_identity_mutation_lock_resolves_target_alias(identity_tool, tmp_path):
    tool, target, _, _ = identity_tool([])
    directory = tmp_path / "models"
    directory.mkdir()
    actual_target = directory / target.name
    target.rename(actual_target)
    target.symlink_to(actual_target)
    tool.workspace.agent_config = SimpleNamespace(
        current_datasource="warehouse",
        path_manager=SimpleNamespace(semantic_model_path=lambda _: directory),
    )

    with tool.workspace.identity_mutation_lock(target) as locked_directory:
        assert locked_directory == directory


def test_cross_file_metric_writes_serialize_across_tool_instances(tmp_path, osi_schema_validator):
    directory = tmp_path / "subject/semantic_models/warehouse"
    directory.mkdir(parents=True)
    targets = [directory / "sales.yml", directory / "summary.yml"]
    for target in targets:
        target.write_text(
            yaml.safe_dump(
                {"version": "0.3.0.dev0", "name": target.stem, "datasets": [{"name": "orders", "source": "orders"}]}
            )
        )
    ready = threading.Barrier(2, timeout=5)

    def upsert(target):
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=_bound_state(target, name=target.stem),
        )
        tool.workspace.agent_config = SimpleNamespace(project_root=tmp_path, current_datasource="warehouse")
        ready.wait()
        return SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(
            str(target), [_osi_metric("revenue", "SUM(orders.amount)")]
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(upsert, targets))

    assert sorted(result.success for result in results) == [0, 1]
    errors = [result.error for result in results if result.error]
    assert len(errors) == 1 and "duplicate_metric" in errors[0]
    metrics = [m["name"] for target in targets for m in yaml.safe_load(target.read_text()).get("metrics", [])]
    assert metrics == ["revenue"]


@pytest.mark.parametrize("replacement", [[], [{"vendor_name": "DATUS", "data": {"uid": "model-mistake"}}]])
def test_edit_file_preserves_existing_uid(identity_tool, replacement):
    from datus.tools.semantic_tools.metric_identity import ensure_metric_uid, metric_uid

    metric = _osi_metric("revenue", "SUM(orders.amount)")
    ensure_metric_uid(metric)
    tool, target, state, _ = identity_tool([metric])
    original = target.read_text()
    document = yaml.safe_load(original)
    candidate = document["metrics"][0]
    candidate["nonportable_extensions"] = replacement
    candidate["description"] = "Changed by edit_file"
    result = tool.edit_file(str(target), original, yaml.safe_dump(document, sort_keys=False))
    assert result.success == 1
    edited = yaml.safe_load(target.read_bytes())["metrics"][0]
    assert metric_uid(edited) == metric_uid(metric)
    assert edited["description"] == "Changed by edit_file"
    assert state.touched_metric_names == ["revenue"]


def test_final_uid_preparation_tracks_legacy_metrics_and_rolls_back(identity_tool):
    tool, target, state, evidence = identity_tool([_osi_metric("revenue", "SUM(orders.amount)")])
    original = target.read_bytes()
    evidence.record_semantic_artifact_validation("sales", target, validation_scope="all")
    evidence.validation_passed = True
    identities = tool.workspace.ensure_metric_uids(str(target))
    assert len(identities["revenue"]) == 24
    assert state.touched_metric_names == ["revenue"]
    assert state.artifact_snapshot_content == original
    state.require_selected_revision(target)
    assert not evidence.validation_passed
    assert not evidence.semantic_artifact_validation_passed("sales", target, required_scope="all")
    prepared_content = target.read_bytes()
    assert tool.workspace.ensure_metric_uids(str(target)) == identities
    assert target.read_bytes() == prepared_content
    assert "ensure_metric_uids" not in {item.name for item in tool.available_tools()}
    assert tool.workspace.rollback_failed_authoring()
    assert target.read_bytes() == original
    state.require_selected_revision(target)


def test_final_uid_preparation_covers_metrics_created_by_edit_file(identity_tool):
    from datus.tools.semantic_tools.metric_identity import metric_uid

    tool, target, state, evidence = identity_tool([])
    original = target.read_text()
    document = yaml.safe_load(original)
    document["metrics"] = [_osi_metric("revenue", "SUM(orders.amount)")]
    result = tool.edit_file(str(target), original, yaml.safe_dump(document, sort_keys=False))
    assert result.success == 1
    assert state.touched_metric_names == ["revenue"]
    edited = yaml.safe_load(target.read_bytes())["metrics"][0]
    assert metric_uid(edited) == ""
    evidence.record_semantic_artifact_validation("sales", target, validation_scope="all")

    identities = tool.workspace.ensure_metric_uids(str(target))
    prepared = yaml.safe_load(target.read_bytes())["metrics"][0]
    assert len(identities["revenue"]) == 24
    assert metric_uid(prepared) == identities["revenue"]
    assert state.touched_metric_names == ["revenue"]
    assert state.artifact_snapshot_content == original.encode("utf-8")
    assert not evidence.semantic_artifact_validation_passed("sales", target, required_scope="all")
    state.require_selected_revision(target)


def test_upsert_copied_metric_assigns_distinct_host_uid(identity_tool):
    from datus.tools.semantic_tools.metric_identity import ensure_metric_uid, metric_uid

    metric = _osi_metric("revenue", "SUM(orders.amount)")
    ensure_metric_uid(metric)
    tool, target, state, _ = identity_tool([metric])
    copied = {**metric, "name": "other_revenue"}
    result = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(str(target), json.dumps([copied]))
    assert result.success == 1
    assert result.result["created"] == ["other_revenue"]
    authored = yaml.safe_load(target.read_bytes())["metrics"]
    assert authored[0] == metric
    assert metric_uid(authored[1]) != metric_uid(metric)
    assert len(metric_uid(authored[1])) == 24
    state.require_selected_revision(target)


@pytest.mark.parametrize("scenario", ["external", "retained", "legacy"])
def test_edit_file_copied_uid_is_replaced_before_final_validation(identity_tool, scenario):
    from datus.tools.semantic_tools.metric_identity import ensure_metric_uid, metric_uid

    source = _osi_metric("source_revenue", "SUM(orders.amount)")
    ensure_metric_uid(source)
    legacy = _osi_metric("revenue", "SUM(orders.amount)")
    prior = {"external": [], "retained": [source], "legacy": [legacy]}[scenario]
    tool, target, state, _ = identity_tool(prior)
    original = target.read_text()
    document = yaml.safe_load(original)
    candidate = {**source, "name": "revenue"}
    document["metrics"] = [metric for metric in prior if metric["name"] != "revenue"] + [candidate]

    result = tool.edit_file(str(target), original, yaml.safe_dump(document, sort_keys=False))

    assert result.success == 1
    edited = {metric["name"]: metric for metric in yaml.safe_load(target.read_bytes())["metrics"]}
    assert metric_uid(edited["revenue"]) == ""
    assert {name: metric for name, metric in edited.items() if name != "revenue"} == {
        metric["name"]: metric for metric in prior if metric["name"] != "revenue"
    }
    identities = tool.workspace.ensure_metric_uids(str(target))
    assert len(identities["revenue"]) == 24
    assert identities["revenue"] != metric_uid(source)
    prepared = target.read_bytes()
    assert tool.workspace.ensure_metric_uids(str(target)) == identities
    assert target.read_bytes() == prepared
    state.require_selected_revision(target)


def test_edit_file_rename_preserves_authoritative_uid(identity_tool):
    from datus.tools.semantic_tools.metric_identity import ensure_metric_uid, metric_uid

    source = _osi_metric("revenue", "SUM(orders.amount)")
    ensure_metric_uid(source)
    tool, target, state, _ = identity_tool([source])
    original = target.read_text()
    document = yaml.safe_load(original)
    document["metrics"][0]["name"] = "net_revenue"

    result = tool.edit_file(str(target), original, yaml.safe_dump(document, sort_keys=False))

    assert result.success == 1
    renamed = yaml.safe_load(target.read_bytes())["metrics"][0]
    assert renamed["name"] == "net_revenue"
    assert metric_uid(renamed) == metric_uid(source)
    assert state.touched_metric_names == ["net_revenue", "revenue"]
    assert tool.workspace.ensure_metric_uids(str(target)) == {"net_revenue": metric_uid(source)}
    state.require_selected_revision(target)


def test_edit_file_can_remove_metric_with_invalid_uid(identity_tool):
    source = _osi_metric("revenue", "SUM(orders.amount)")
    source["nonportable_extensions"] = [{"vendor_name": "DATUS", "data": {"uid": 123}}]
    tool, target, state, _ = identity_tool([source])
    original = target.read_text()
    document = yaml.safe_load(original)
    document["metrics"] = []

    result = tool.edit_file(str(target), original, yaml.safe_dump(document, sort_keys=False))

    assert result.success == 1
    assert yaml.safe_load(target.read_bytes())["metrics"] == []
    assert state.touched_metric_names == ["revenue"]
    assert tool.workspace.ensure_metric_uids(str(target)) == {}


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("incoming_uid", ["tz4a98xxat96iws9zmbrgj3a", 123])
def test_upsert_without_prior_uid_uses_host_identity(identity_tool, existing, incoming_uid):
    from datus.tools.semantic_tools.metric_identity import metric_uid

    metric = _osi_metric("revenue", "SUM(orders.amount)")
    tool, target, state, _ = identity_tool([metric] if existing else [])
    metric["nonportable_extensions"] = [{"vendor_name": "DATUS", "data": {"uid": incoming_uid, "unit": "USD"}}]

    result = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(str(target), json.dumps([metric]))

    assert result.success == 1
    authored = yaml.safe_load(target.read_bytes())["metrics"][0]
    assert metric_uid(authored) != incoming_uid
    assert len(metric_uid(authored)) == 24
    assert authored["nonportable_extensions"][0]["data"]["unit"] == "USD"
    assert SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(str(target), json.dumps([metric])).result[
        "unchanged"
    ] == ["revenue"]
    state.require_selected_revision(target)


@pytest.mark.parametrize("operation", ["upsert", "upsert_batch", "edit_file"])
def test_conflicting_metric_names_do_not_mutate_file(identity_tool, operation):
    existing = _osi_metric("revenue", "SUM(orders.amount)")
    tool, target, state, evidence = identity_tool([] if operation == "upsert_batch" else [existing])
    original = target.read_bytes()
    candidate = _osi_metric("REVENUE", "SUM(orders.amount)")
    if operation == "edit_file":
        document = yaml.safe_load(original)
        document["metrics"].append(candidate)
        result = tool.edit_file(str(target), original.decode("utf-8"), yaml.safe_dump(document, sort_keys=False))
    else:
        incoming = [existing, candidate] if operation == "upsert_batch" else [candidate]
        result = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(str(target), json.dumps(incoming))
    assert result.success == 0
    assert "Metric name conflict" in result.error
    assert "revenue" in result.error and "REVENUE" in result.error
    assert target.read_bytes() == original
    assert not state.touched_metric_names
    assert not state.artifact_snapshot_path
    assert not evidence.mutated_artifact_paths


def test_edit_file_can_repair_existing_case_conflict_and_preserve_uids(identity_tool):
    from datus.tools.semantic_tools.metric_identity import ensure_metric_uid, metric_uid

    metrics = [_osi_metric(name, "SUM(orders.amount)") for name in ("revenue", "REVENUE")]
    for metric in metrics:
        ensure_metric_uid(metric)
    tool, target, state, _ = identity_tool(metrics)
    original = target.read_text()
    document = yaml.safe_load(original)
    document["metrics"][0].pop("nonportable_extensions")
    document["metrics"][1]["name"] = "gross_revenue"
    result = tool.edit_file(str(target), original, yaml.safe_dump(document, sort_keys=False))
    assert result.success == 1
    edited = yaml.safe_load(target.read_bytes())["metrics"]
    assert [metric_uid(metric) for metric in edited] == [metric_uid(metric) for metric in metrics]
    assert tool.workspace.ensure_metric_uids(str(target)) == {
        "revenue": metric_uid(metrics[0]),
        "gross_revenue": metric_uid(metrics[1]),
    }
    state.require_selected_revision(target)


@pytest.fixture
def osi_schema_validator(monkeypatch):
    validator = Mock(return_value=None)
    monkeypatch.setattr(SemanticModelWorkspace, "validate_document", staticmethod(validator))
    return validator


class TestSemanticModelFilesystemTools:
    @pytest.mark.parametrize("rewrite_uid", [False, True])
    def test_osi_edit_rejects_duplicate_yaml_keys_before_writing(self, tmp_path, rewrite_uid):
        from datus.tools.semantic_tools.metric_identity import ensure_metric_uid, metric_uid

        metric = _osi_metric("revenue", "SUM(orders.amount)")
        ensure_metric_uid(metric)
        document = {
            "version": "0.3.0.dev0",
            "name": "sales",
            "datasets": [
                {
                    "name": "orders",
                    "source": "orders",
                    "fields": [
                        {
                            "name": "amount",
                            "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "amount"}]},
                        }
                    ],
                }
            ],
            "relationships": [],
            "metrics": [metric],
        }
        target = tmp_path / "sales.yml"
        original = yaml.safe_dump(document, sort_keys=False)
        target.write_text(original)
        candidate = original.replace("source: orders", "source: analytics.orders")
        if rewrite_uid:
            candidate = candidate.replace(metric_uid(metric), "model-mistake")
        on_mutation = Mock()
        tool = SemanticModelFilesystemTools(root_path=str(tmp_path), mutation_callback=on_mutation)

        rejected = tool.edit_file(str(target), original, candidate + "relationships: []\n")

        assert rejected.success == 0
        assert "duplicate field `relationships`" in rejected.error
        assert rejected.result["written"] is False
        assert target.read_bytes() == original.encode()
        on_mutation.assert_not_called()

        repaired = tool.edit_file(str(target), original, candidate)
        assert repaired.success == 1, repaired.error
        saved = yaml.safe_load(target.read_text())
        assert saved["datasets"][0]["source"] == "analytics.orders"
        assert metric_uid(saved["metrics"][0]) == metric_uid(metric)
        on_mutation.assert_called_once_with(target)

    def test_osi_available_tools_include_narrow_dataset_mutations(self, tmp_path):
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
        )

        tool_names = {
            tool.name
            for tool in [*tool.available_tools(), *SemanticModelEditingTools(tool.workspace).available_tools()]
        }

        assert tool_names == {
            "read_file",
            "read_image",
            "edit_file",
            "upsert_osi_metrics",
            "delete_osi_metrics",
            "delete_osi_semantic_model",
            "upsert_osi_datasets",
            "delete_osi_datasets",
            "glob",
            "grep",
        }

    def test_bound_dataset_repair_can_be_followed_by_metric_upsert(self, tmp_path, osi_schema_validator):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        original_document = {
            "version": "0.3.0.dev0",
            "name": "sales",
            "datasets": [
                {
                    "name": "orders",
                    "source": "analytics.orders",
                    "fields": [
                        {
                            "name": "ordered_at",
                            "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "ordered_at"}]},
                            "dimension": {"is_time": True},
                        }
                    ],
                },
                {"name": "obsolete_orders_query", "source": "SELECT 1 AS unused"},
            ],
            "relationships": [],
            "metrics": [],
        }
        target.write_text(yaml.safe_dump(original_document, sort_keys=False), encoding="utf-8")
        original_content = target.read_bytes()
        state = _bound_state(target)
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            mutation_guard=state.require_bound_path,
            osi_target_state=state,
        )
        repaired_dataset = dict(original_document["datasets"][0])
        repaired_dataset["fields"] = [
            *repaired_dataset["fields"],
            {
                "name": "order_id",
                "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "order_id"}]},
                "datatype": "Integer",
            },
        ]

        dataset_result = SemanticModelEditingTools(tool.workspace).upsert_osi_datasets(
            str(target.relative_to(tmp_path)), json.dumps([repaired_dataset])
        )
        delete_result = SemanticModelEditingTools(tool.workspace).delete_osi_datasets(
            str(target.relative_to(tmp_path)),
            ["obsolete_orders_query"],
        )
        order_count = _osi_metric("order_count", "COUNT(DISTINCT orders.order_id)")
        order_count["datatype"] = "Integer"
        metric_result = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(
            str(target.relative_to(tmp_path)),
            json.dumps([order_count]),
        )

        assert dataset_result.success == 1
        assert delete_result.success == 1
        assert metric_result.success == 1
        assert state.touched_dataset_names == ["orders", "obsolete_orders_query"]
        assert state.touched_metric_names == ["order_count"]
        assert state.artifact_snapshot_content == original_content
        model = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert [dataset["name"] for dataset in model["datasets"]] == ["orders"]
        assert [field["name"] for field in model["datasets"][0]["fields"]] == ["ordered_at", "order_id"]
        assert model["datasets"][0]["fields"][1]["datatype"] == "Integer"
        assert [metric["name"] for metric in model["metrics"]] == ["order_count"]
        assert model["metrics"][0]["datatype"] == "Integer"
        assert osi_schema_validator.call_count == 3

    @pytest.mark.parametrize("structured", [False, True])
    def test_osi_semantic_model_dataset_upsert_preserves_metrics_and_relationships(
        self,
        tmp_path,
        osi_schema_validator,
        structured,
    ):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text(
            yaml.safe_dump(
                {
                    "version": "0.3.0.dev0",
                    "name": "sales",
                    "datasets": [{"name": "orders", "source": "analytics.orders"}],
                    "relationships": [{"name": "orders_to_customers"}],
                    "metrics": [_osi_metric("revenue", "SUM(orders.amount)")],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        state = OsiSemanticModelTargetState()
        state.select(
            {
                "semantic_model_name": "sales",
                "semantic_model_file": str(target.relative_to(tmp_path)),
                "absolute_path": str(target),
                "artifact_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            },
            mode="planned",
        )
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            mutation_guard=state.require_planned_path,
            mutation_callback=state.record_planned_write,
            osi_target_state=state,
        )
        query_dataset = {
            "name": "retention_query_dataset",
            "source": "WITH cohort AS (SELECT user_id FROM users) SELECT COUNT(*) AS users FROM cohort",
            "description": "One row containing the retained-user result.",
            "ai_context": {"instructions": "Use for the exact retention result grain."},
            "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"source_type": "query"}}],
        }

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_datasets(
            str(target.relative_to(tmp_path)),
            [query_dataset] if structured else json.dumps([query_dataset]),
        )

        assert result.success == 1
        assert result.result["created"] == ["retention_query_dataset"]
        document = yaml.safe_load(target.read_text(encoding="utf-8"))
        model = document
        assert model["relationships"] == [{"name": "orders_to_customers"}]
        assert model["metrics"] == [_osi_metric("revenue", "SUM(orders.amount)")]
        authored_query_dataset = model["datasets"][-1]
        assert {key: value for key, value in authored_query_dataset.items() if key != "nonportable_extensions"} == {
            key: value for key, value in query_dataset.items() if key != "nonportable_extensions"
        }
        assert authored_query_dataset["nonportable_extensions"][0]["data"] == {
            "source_type": "query",
            "v": datus_extension_version(),
        }
        assert state.target_mutated is True
        assert state.planned_dataset_names == ["retention_query_dataset"]
        assert set(tool.name for tool in tool.available_tools()) == {
            "read_file",
            "read_image",
            "edit_file",
            "glob",
            "grep",
        }
        osi_schema_validator.assert_called_once()

    def test_planned_dataset_update_is_recorded(self, tmp_path, osi_schema_validator):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text(
            yaml.safe_dump(
                {
                    "version": "0.3.0.dev0",
                    "name": "sales",
                    "datasets": [{"name": "orders", "source": "analytics.orders"}],
                }
            ),
            encoding="utf-8",
        )
        state = OsiSemanticModelTargetState()
        state.select(
            {
                "semantic_model_name": "sales",
                "semantic_model_file": str(target.relative_to(tmp_path)),
                "absolute_path": str(target),
                "artifact_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            },
            mode="planned",
        )
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            mutation_guard=state.require_planned_path,
            mutation_callback=state.record_planned_write,
            osi_target_state=state,
        )

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_datasets(
            str(target.relative_to(tmp_path)),
            json.dumps([{"name": "orders", "source": "SELECT * FROM analytics.orders"}]),
        )

        assert result.success == 1
        assert result.result["updated"] == ["orders"]
        assert state.planned_dataset_names == ["orders"]

    def test_osi_edit_records_changed_dataset(self, tmp_path, osi_schema_validator):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text(
            "version: 0.3.0.dev0\nname: sales\ndatasets:\n  - name: orders\n    source: analytics.orders\n",
            encoding="utf-8",
        )
        state = OsiSemanticModelTargetState()
        state.select(
            {
                "semantic_model_name": "sales",
                "semantic_model_file": str(target.relative_to(tmp_path)),
                "absolute_path": str(target),
                "artifact_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            },
            mode="planned",
        )
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            mutation_guard=state.require_planned_path,
            mutation_callback=state.record_planned_write,
            osi_target_state=state,
        )

        result = tool.edit_file(
            str(target.relative_to(tmp_path)),
            "source: analytics.orders",
            "source: SELECT * FROM analytics.orders",
        )

        assert result.success == 1
        assert state.planned_dataset_names == ["orders"]

    def test_delete_osi_datasets_is_scoped_tolerant_and_retryable(self, tmp_path, osi_schema_validator):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text(
            yaml.safe_dump(
                {
                    "version": "0.3.0.dev0",
                    "name": "sales",
                    "description": "Sales domain",
                    "datasets": [
                        {"name": "orders", "source": "analytics.orders"},
                        {"name": "Customers", "source": "analytics.customers"},
                    ],
                    "relationships": [
                        {
                            "name": "orders_to_customers",
                            "from": "orders",
                            "to": "Customers",
                            "from_columns": ["customer_id"],
                            "to_columns": ["customer_id"],
                        }
                    ],
                    "metrics": [_osi_metric("revenue", "SUM(orders.amount)")],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        state = OsiSemanticModelTargetState()
        state.select(
            {
                "semantic_model_name": "sales",
                "semantic_model_file": str(target.relative_to(tmp_path)),
                "absolute_path": str(target),
                "artifact_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            },
            mode="planned",
        )
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            mutation_guard=state.require_planned_path,
            mutation_callback=state.record_planned_write,
            osi_target_state=state,
        )

        result = SemanticModelEditingTools(tool.workspace).delete_osi_datasets(
            str(target.relative_to(tmp_path)),
            [" Customers ", "customers", "missing_dataset"],
        )

        assert result.success == 1
        assert result.result["requested"] == ["Customers", "missing_dataset"]
        assert result.result["deleted"] == ["Customers"]
        assert result.result["already_absent"] == ["missing_dataset"]
        assert result.result["remaining"] == ["orders"]
        document = yaml.safe_load(target.read_text(encoding="utf-8"))
        model = document
        assert model["description"] == "Sales domain"
        assert model["relationships"][0]["to"] == "Customers"
        assert model["metrics"] == [_osi_metric("revenue", "SUM(orders.amount)")]
        assert state.target_mutated is True

        after_delete = target.read_bytes()
        retry = SemanticModelEditingTools(tool.workspace).delete_osi_datasets(
            str(target.relative_to(tmp_path)), ["customers"]
        )

        assert retry.success == 1
        assert retry.result["deleted"] == []
        assert retry.result["already_absent"] == ["customers"]
        assert target.read_bytes() == after_delete

        restored = SemanticModelEditingTools(tool.workspace).upsert_osi_datasets(
            str(target.relative_to(tmp_path)),
            json.dumps([{"name": "Customers", "source": "analytics.customers"}]),
        )

        assert restored.success == 1
        assert restored.result["created"] == ["Customers"]
        restored_model = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert [dataset["name"] for dataset in restored_model["datasets"]] == ["orders", "Customers"]
        assert osi_schema_validator.call_count == 2

    def test_delete_osi_datasets_rejects_invalid_empty_model_without_changing_file(self, tmp_path, monkeypatch):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text(
            "version: 0.3.0.dev0\nname: sales\ndatasets:\n  - name: orders\n    source: analytics.orders\nrelationships: []\nmetrics: []\n",
            encoding="utf-8",
        )
        original = target.read_bytes()
        validator = Mock(return_value="datasets: [] should be non-empty")
        monkeypatch.setattr(SemanticModelWorkspace, "validate_document", staticmethod(validator))
        state = OsiSemanticModelTargetState()
        state.select(
            {
                "semantic_model_name": "sales",
                "semantic_model_file": str(target.relative_to(tmp_path)),
                "absolute_path": str(target),
                "artifact_sha256": hashlib.sha256(original).hexdigest(),
            },
            mode="planned",
        )
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            mutation_guard=state.require_planned_path,
            mutation_callback=state.record_planned_write,
        )

        result = SemanticModelEditingTools(tool.workspace).delete_osi_datasets(
            str(target.relative_to(tmp_path)), ["orders"]
        )

        assert result.success == 0
        assert "should be non-empty" in result.error
        assert target.read_bytes() == original
        assert state.target_mutated is False

    def test_osi_dataset_upsert_creates_first_valid_document_without_shell(
        self,
        tmp_path,
        osi_schema_validator,
    ):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        state = _planned_state(target)
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            mutation_guard=state.require_planned_path,
            mutation_callback=state.record_planned_write,
            osi_target_state=state,
        )

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_datasets(
            str(target.relative_to(tmp_path)),
            json.dumps([{"name": "orders", "source": "analytics.orders"}]),
            create_model_name="sales",
        )

        assert result.success == 1
        assert result.result["created"] == ["orders"]
        document = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert document == {
            "version": "0.3.0.dev0",
            "name": "sales",
            "datasets": [{"name": "orders", "source": "analytics.orders"}],
            "relationships": [],
            "metrics": [],
        }
        assert state.target_mutated is True
        osi_schema_validator.assert_called_once()

    def test_osi_edit_rejects_invalid_document_without_changing_file(self, tmp_path, monkeypatch):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text(
            "version: 0.3.0.dev0\nname: sales\ndatasets:\n  - name: orders\n    source: analytics.orders\nrelationships: []\nmetrics: []\n",
            encoding="utf-8",
        )
        original = target.read_text(encoding="utf-8")
        validator = Mock(return_value="datasets must not be empty")
        monkeypatch.setattr(SemanticModelWorkspace, "validate_document", staticmethod(validator))
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
        )

        result = tool.edit_file(
            str(target.relative_to(tmp_path)),
            "datasets:\n  - name: orders\n    source: analytics.orders\n",
            "datasets: []\n",
        )

        assert result.success == 0
        assert "must not be empty" in result.error
        assert target.read_text(encoding="utf-8") == original
        validator.assert_called_once()

    def test_query_backed_dataset_upsert_updates_same_name_with_revised_sql(
        self,
        tmp_path,
        osi_schema_validator,
    ):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        existing_dataset = {
            "name": "retained_users",
            "source": "SELECT user_id FROM retained_users",
            "metrics": [{"name": "declared_later", "expression": {"sql": "COUNT(*)"}}],
            "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"source_type": "query"}}],
        }
        target.write_text(
            yaml.safe_dump(
                {"version": "0.3.0.dev0", "name": "sales", "datasets": [existing_dataset]},
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
        )
        conflicting_dataset = {
            **existing_dataset,
            "source": "SELECT user_id FROM newly_retained_users",
        }

        del conflicting_dataset["metrics"]
        result = SemanticModelEditingTools(tool.workspace).upsert_osi_datasets(
            str(target.relative_to(tmp_path)),
            json.dumps([conflicting_dataset]),
        )

        assert result.success == 1
        assert result.result["updated"] == ["retained_users"]
        authored = yaml.safe_load(target.read_text(encoding="utf-8"))["datasets"][0]
        assert authored["source"] == "SELECT user_id FROM newly_retained_users"
        assert authored["nonportable_extensions"][0]["data"]["source_type"] == "query"
        assert authored["metrics"] == existing_dataset["metrics"]
        osi_schema_validator.assert_called_once()

    def test_query_backed_dataset_source_identity_normalizes_line_endings(
        self,
        tmp_path,
        osi_schema_validator,
    ):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        existing_dataset = {
            "name": "retained_users",
            "source": "SELECT user_id\r\nFROM retained_users\r\n",
            "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"source_type": "query"}}],
        }
        target.write_text(
            yaml.safe_dump(
                {"version": "0.3.0.dev0", "name": "sales", "datasets": [existing_dataset]},
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
        )
        incoming_dataset = {
            **existing_dataset,
            "source": "SELECT user_id\nFROM retained_users",
        }

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_datasets(
            str(target.relative_to(tmp_path)),
            json.dumps([incoming_dataset]),
        )

        assert result.success == 1
        assert result.result["updated"] == ["retained_users"]
        osi_schema_validator.assert_called_once()

    def test_query_backed_dataset_upsert_allows_source_used_by_another_model(
        self,
        tmp_path,
        osi_schema_validator,
    ):
        model_dir = tmp_path / "subject" / "semantic_models" / "warehouse"
        model_dir.mkdir(parents=True)
        source_sql = "SELECT region, COUNT(*) AS order_count\nFROM orders GROUP BY region"
        existing = model_dir / "regional_orders.yml"
        existing.write_text(
            yaml.safe_dump(
                {
                    "name": "regional_orders",
                    "datasets": [
                        {
                            "name": "orders_by_region",
                            "source": source_sql.replace("\n", "\r\n"),
                            "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"source_type": "query"}}],
                        }
                    ],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        target = model_dir / "sales.yml"
        state = _planned_state(target)
        evidence = GenerationEvidence()
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            mutation_guard=state.require_planned_path,
            mutation_callback=state.record_planned_write,
            osi_target_state=state,
            generation_evidence=evidence,
        )

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_datasets(
            str(target.relative_to(tmp_path)),
            json.dumps(
                [
                    {
                        "name": "regional_order_counts",
                        "source": source_sql,
                    }
                ]
            ),
            create_model_name="sales",
        )

        assert result.success == 1
        assert result.result["created"] == ["regional_order_counts"]
        authored = yaml.safe_load(target.read_text(encoding="utf-8"))["datasets"][0]
        assert authored["source"] == source_sql
        assert authored["nonportable_extensions"][0]["data"]["source_type"] == "query"
        osi_schema_validator.assert_called_once()

    @pytest.mark.parametrize(
        "exact_sql",
        [
            "WITH\r\nscoped AS (SELECT * FROM sales)\nSELECT COUNT(*) AS sale_count FROM scoped;",
            "SELECT\tCOUNT(*) AS sale_count FROM sales;",
        ],
    )
    def test_query_backed_dataset_upsert_accepts_generated_sql(
        self,
        tmp_path,
        osi_schema_validator,
        exact_sql,
    ):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text(
            "version: 0.3.0.dev0\nname: sales\ndatasets: []\n",
            encoding="utf-8",
        )
        evidence = GenerationEvidence()
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            generation_evidence=evidence,
        )

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_datasets(
            str(target.relative_to(tmp_path)),
            json.dumps(
                [
                    {
                        "name": "scoped_sales",
                        "source": exact_sql,
                        "description": "One row containing the scoped sale count.",
                        "ai_context": {"instructions": "Use for the generated scoped result."},
                    }
                ]
            ),
        )

        assert result.success == 1
        dataset = yaml.safe_load(target.read_text(encoding="utf-8"))["datasets"][0]
        assert dataset["source"] == exact_sql
        extension_data = dataset["nonportable_extensions"][0]["data"]
        assert extension_data == {"source_type": "query", "v": datus_extension_version()}

    def test_generated_query_can_replace_same_named_dataset_source(
        self,
        tmp_path,
        osi_schema_validator,
    ):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text(
            yaml.safe_dump(
                {
                    "version": "0.3.0.dev0",
                    "name": "sales",
                    "datasets": [
                        {
                            "name": "retained_users",
                            "source": "SELECT user_id FROM retained_users WHERE cohort = 'old'",
                            "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"source_type": "query"}}],
                        }
                    ],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        exact_sql = "SELECT user_id FROM retained_users WHERE cohort = 'current'"
        evidence = GenerationEvidence()
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            generation_evidence=evidence,
        )

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_datasets(
            str(target.relative_to(tmp_path)),
            json.dumps(
                [
                    {
                        "name": "retained_users",
                        "source": exact_sql,
                        "description": "Current retained-user cohort.",
                    }
                ]
            ),
        )

        assert result.success == 1
        assert result.result["updated"] == ["retained_users"]
        dataset = yaml.safe_load(target.read_text(encoding="utf-8"))["datasets"][0]
        assert dataset["source"] == exact_sql
        assert dataset["nonportable_extensions"][0]["data"]["source_type"] == "query"
        osi_schema_validator.assert_called_once()

    def test_query_source_extension_preserves_object_payload(self, tmp_path):
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
        )

        extensions = tool.workspace.query_source_extensions(
            [{"vendor_name": "DATUS", "data": {"owner": "semantic-authoring"}}]
        )

        assert isinstance(extensions[0]["data"], dict)
        assert extensions[0]["data"] == {
            "owner": "semantic-authoring",
            "source_type": "query",
            "v": datus_extension_version(),
        }

    def test_existing_query_backed_dataset_can_be_replaced_with_physical_source(
        self,
        tmp_path,
        osi_schema_validator,
    ):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        existing_dataset = {
            "name": "retained_users",
            "source": "SELECT user_id FROM retained_users",
            "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"source_type": "query"}}],
        }
        target.write_text(
            yaml.safe_dump(
                {"version": "0.3.0.dev0", "name": "sales", "datasets": [existing_dataset]},
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
        )

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_datasets(
            str(target.relative_to(tmp_path)),
            json.dumps(
                [
                    {
                        "name": "retained_users",
                        "source": "analytics.retained_users",
                    }
                ]
            ),
        )

        assert result.success == 1
        assert result.result["updated"] == ["retained_users"]
        authored = yaml.safe_load(target.read_text(encoding="utf-8"))["datasets"][0]
        assert authored == {"name": "retained_users", "source": "analytics.retained_users"}
        osi_schema_validator.assert_called_once()

    @pytest.mark.parametrize("structured", [False, True])
    def test_upsert_osi_metrics_preserves_semantic_objects(self, tmp_path, osi_schema_validator, structured):
        project = tmp_path / "project"
        target = project / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text(
            """
version: 0.3.0.dev0
name: sales
description: Sales domain
datasets:
  - name: orders
    source: orders
    fields:
      - name: amount
        expression:
          dialects:
            - dialect: ANSI_SQL
              expression: amount
        dimension:
          is_time: false
relationships:
  - name: orders_to_customers
    from: orders
    to: customers
    from_columns: [customer_id]
    to_columns: [customer_id]
metrics:
  - name: revenue
    description: Old definition
    expression:
      dialects:
        - dialect: ANSI_SQL
          expression: SUM(amount)
""".lstrip(),
            encoding="utf-8",
        )
        before = yaml.safe_load(target.read_text(encoding="utf-8"))
        tool = SemanticModelFilesystemTools(
            root_path=str(project),
            current_node="semantic_modeling",
            osi_target_state=_bound_state(target),
        )

        incoming = [
            {
                "name": "revenue",
                "description": "Corrected definition",
                "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "SUM(net_amount)"}]},
            },
            _osi_metric("order_count", "COUNT(*)"),
        ]
        original_incoming = json.dumps(incoming)
        result = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(
            "subject/semantic_models/warehouse/sales.yml", incoming if structured else json.dumps(incoming)
        )

        assert result.success == 1
        assert result.result["created"] == ["order_count"]
        assert result.result["updated"] == ["revenue"]
        after = yaml.safe_load(target.read_text(encoding="utf-8"))
        before_model = before
        after_model = after
        assert {key: value for key, value in after_model.items() if key != "metrics"} == {
            key: value for key, value in before_model.items() if key != "metrics"
        }
        assert [metric["name"] for metric in after_model["metrics"]] == ["revenue", "order_count"]
        assert after_model["metrics"][0]["description"] == "Corrected definition"
        assert json.dumps(incoming) == original_incoming
        osi_schema_validator.assert_called_once()

    def test_delete_osi_metrics_is_scoped_and_tolerates_absent_names(self, tmp_path, osi_schema_validator):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text(
            yaml.safe_dump(
                {
                    "version": "0.3.0.dev0",
                    "name": "sales",
                    "description": "Sales domain",
                    "datasets": [{"name": "orders", "source": "orders"}],
                    "relationships": [{"name": "orders_to_customers"}],
                    "metrics": [_osi_metric("revenue", "SUM(orders.amount)"), _osi_metric("order_count", "COUNT(*)")],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        before = yaml.safe_load(target.read_text(encoding="utf-8"))
        evidence = GenerationEvidence(validation_passed=True, metric_kb_sync_passed=True)
        evidence.record_semantic_artifact_validation("sales", target)
        state = _bound_state(target)
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=state,
            mutation_callback=evidence.invalidate_artifact_evidence,
        )

        result = SemanticModelEditingTools(tool.workspace).delete_osi_metrics(
            str(target.relative_to(tmp_path)),
            ["revenue", "missing_metric", "revenue", ""],
        )

        assert result.success == 1
        assert result.result["requested"] == ["revenue", "missing_metric"]
        assert result.result["deleted"] == ["revenue"]
        assert result.result["already_absent"] == ["missing_metric"]
        assert result.result["remaining"] == ["order_count"]
        after = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert {key: value for key, value in after.items() if key != "metrics"} == {
            key: value for key, value in before.items() if key != "metrics"
        }
        assert state.touched_metric_names == ["revenue", "missing_metric"]
        assert evidence.validation_passed is False
        assert evidence.kb_sync_passed is False
        osi_schema_validator.assert_called_once()

    def test_delete_and_upsert_can_reverse_each_other_in_one_run(self, tmp_path, osi_schema_validator):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        metric = _osi_metric("revenue", "SUM(orders.amount)")
        target.write_text(
            yaml.safe_dump(
                {
                    "version": "0.3.0.dev0",
                    "name": "sales",
                    "datasets": [{"name": "orders", "source": "orders"}],
                    "metrics": [metric],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        original = target.read_bytes()
        state = _bound_state(target)
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=state,
        )
        path = str(target.relative_to(tmp_path))

        assert SemanticModelEditingTools(tool.workspace).delete_osi_metrics(path, [" Revenue "]).success == 1
        assert state.touched_metric_names == ["revenue"]

        assert SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(path, json.dumps([metric])).success == 1
        assert state.touched_metric_names == ["revenue"]

        assert SemanticModelEditingTools(tool.workspace).delete_osi_metrics(path, ["revenue"]).success == 1
        assert state.touched_metric_names == ["revenue"]
        assert tool.workspace.rollback_failed_authoring() is True
        assert target.read_bytes() == original
        assert state.touched_metric_names == []

    def test_absent_metric_delete_preserves_bytes_but_records_cleanup_scope(self, tmp_path, osi_schema_validator):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text(
            "version: 0.3.0.dev0\nname: sales\ndatasets: []\n",
            encoding="utf-8",
        )
        original = target.read_bytes()
        mutation_callback = Mock()
        state = _bound_state(target)
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=state,
            mutation_callback=mutation_callback,
        )

        result = SemanticModelEditingTools(tool.workspace).delete_osi_metrics(
            str(target.relative_to(tmp_path)), ["stale_metric"]
        )

        assert result.success == 1
        assert result.result["already_absent"] == ["stale_metric"]
        assert target.read_bytes() == original
        assert state.touched_metric_names == ["stale_metric"]
        mutation_callback.assert_called_once_with(target.resolve())
        osi_schema_validator.assert_not_called()

    def test_upsert_invalidates_prior_validation_query_sql_and_sync_evidence(self, tmp_path, osi_schema_validator):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text(
            "version: 0.3.0.dev0\nname: sales\ndatasets:\n  - name: orders\n    source: orders\n",
            encoding="utf-8",
        )
        evidence = GenerationEvidence(
            validation_passed=True,
            metric_sqls={"revenue": "SELECT SUM(amount) FROM orders"},
            semantic_kb_sync_passed=True,
            metric_kb_sync_passed=True,
        )
        evidence.record_semantic_artifact_validation("sales", target)
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=_bound_state(target),
            mutation_callback=evidence.invalidate_artifact_evidence,
        )

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(
            str(target.relative_to(tmp_path)),
            json.dumps([_osi_metric("revenue", "SUM(amount)")]),
        )

        assert result.success == 1
        assert evidence.validation_passed is False
        assert evidence.metric_sqls == {}
        assert evidence.validated_semantic_artifacts == {}
        assert evidence.kb_sync_passed is False

    def test_failed_metric_authoring_can_restore_pre_request_artifact(self, tmp_path, osi_schema_validator):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text(
            "version: 0.3.0.dev0\nname: sales\ndatasets:\n  - name: orders\n    source: orders\n",
            encoding="utf-8",
        )
        original = target.read_bytes()
        state = _bound_state(target)
        state.planned_dataset_names = ["orders"]
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=state,
        )

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(
            str(target.relative_to(tmp_path)),
            json.dumps([_osi_metric("revenue", "SUM(amount)")]),
        )

        assert result.success == 1
        assert target.read_bytes() != original
        assert tool.workspace.rollback_failed_authoring() is True
        assert target.read_bytes() == original
        assert state.touched_metric_names == []
        assert state.planned_dataset_names == []
        assert tool.workspace.rollback_failed_authoring() is False

    def test_full_authoring_failure_restores_artifact_before_dataset_changes(self, tmp_path, osi_schema_validator):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text(
            "version: 0.3.0.dev0\nname: sales\ndatasets:\n  - name: orders\n    source: orders\nmetrics: []\n",
            encoding="utf-8",
        )
        original = target.read_bytes()
        state = OsiSemanticModelTargetState()
        state.select(
            {
                "semantic_model_name": "sales",
                "semantic_model_file": str(target.relative_to(tmp_path)),
                "absolute_path": str(target),
                "artifact_sha256": hashlib.sha256(original).hexdigest(),
            },
            mode="planned",
        )

        def mutation_guard(path):
            return state.require_bound_path(path) if state.bound is not None else state.require_planned_path(path)

        def mutation_callback(_path):
            if state.planned is not None:
                state.record_planned_write()

        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=state,
            mutation_guard=mutation_guard,
            mutation_callback=mutation_callback,
        )
        path = str(target.relative_to(tmp_path))

        assert (
            SemanticModelEditingTools(tool.workspace)
            .upsert_osi_datasets(
                path,
                json.dumps(
                    [
                        {"name": "orders", "source": "orders"},
                        {"name": "customers", "source": "customers"},
                    ]
                ),
            )
            .success
            == 1
        )
        state.select(
            {
                "semantic_model_name": "sales",
                "semantic_model_file": path,
                "absolute_path": str(target),
                "artifact_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            },
            mode="bound",
        )
        assert (
            SemanticModelEditingTools(tool.workspace)
            .upsert_osi_metrics(path, json.dumps([_osi_metric("revenue", "SUM(orders.amount)")]))
            .success
            == 1
        )

        assert tool.workspace.rollback_failed_authoring() is True
        assert target.read_bytes() == original
        assert state.touched_metric_names == []
        assert state.touched_dataset_names == []
        assert state.planned_dataset_names == []

    def test_failed_new_model_authoring_removes_created_artifact(self, tmp_path, osi_schema_validator):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        state = _planned_state(target)
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=state,
            mutation_guard=state.require_planned_path,
            mutation_callback=lambda _path: state.record_planned_write(),
        )

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_datasets(
            str(target.relative_to(tmp_path)),
            json.dumps([{"name": "orders", "source": "orders"}]),
            create_model_name="sales",
        )

        assert result.success == 1
        assert target.is_file()
        assert tool.workspace.rollback_failed_authoring() is True
        assert not target.exists()

    def test_semantic_modeling_stamps_query_source_with_runtime_dosi_version(self, tmp_path):
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
        )

        with patch("datus.tools.semantic_tools.dosi.engine.datus_extension_version", return_value="1.3"):
            extensions = tool.workspace.query_source_extensions([])

        assert extensions[0]["data"] == {"source_type": "query", "v": "1.3"}

    def test_failed_metric_authoring_rollback_preserves_non_utf8_snapshot(self, tmp_path):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text("name: model\ndatasets: []\n", encoding="utf-8")
        state = _bound_state(target)
        state.record_artifact_snapshot(target, b"\xff")
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=state,
        )

        assert tool.workspace.rollback_failed_authoring() is True
        assert target.read_bytes() == b"\xff"
        assert state.artifact_snapshot_content is None

    def test_failed_metric_authoring_rollback_returns_false_on_write_error(self, tmp_path, monkeypatch):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text("name: model\ndatasets: []\n", encoding="utf-8")
        state = _bound_state(target)
        state.record_artifact_snapshot(target, target.read_bytes())
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=state,
        )
        monkeypatch.setattr(
            "datus.tools.func_tool.semantic_model_workspace.atomic_write_bytes",
            Mock(side_effect=OSError("disk full")),
        )

        assert tool.workspace.rollback_failed_authoring() is False
        assert state.artifact_snapshot_content == b"name: model\ndatasets: []\n"

    def test_identical_upsert_preserves_bytes_and_registers_publish_scope(self, tmp_path, osi_schema_validator):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        metric = _osi_metric("revenue", "SUM(amount)")
        metric["nonportable_extensions"] = [{"vendor_name": "DATUS", "data": {"uid": "tz4a98xxat96iws9zmbrgj3a"}}]
        target.write_text(
            yaml.safe_dump(
                {
                    "version": "0.3.0.dev0",
                    "name": "sales",
                    "datasets": [{"name": "orders", "source": "orders"}],
                    "metrics": [metric],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        original_content = target.read_bytes()
        mutation_callback = Mock()
        state = _bound_state(target)
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=state,
            mutation_callback=mutation_callback,
        )

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(
            str(target.relative_to(tmp_path)), json.dumps([metric])
        )

        assert result.success == 1
        assert result.result["created"] == []
        assert result.result["updated"] == []
        assert result.result["unchanged"] == ["revenue"]
        assert target.read_bytes() == original_content
        assert state.touched_metric_names == ["revenue"]
        mutation_callback.assert_not_called()
        osi_schema_validator.assert_not_called()

    @pytest.mark.parametrize("invalid_metrics", [{}, ""])
    def test_upsert_osi_metrics_rejects_present_invalid_metrics_collection(self, tmp_path, invalid_metrics):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        document = {"version": "0.3.0.dev0", "name": "sales", "datasets": [{"name": "orders", "source": "orders"}]}
        document["metrics"] = invalid_metrics
        original = yaml.safe_dump(document, sort_keys=False)
        target.write_text(original, encoding="utf-8")
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=_bound_state(target),
        )

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(
            str(target.relative_to(tmp_path)), json.dumps([_osi_metric("revenue", "SUM(amount)")])
        )

        assert result.success == 0
        assert "metrics must be a list" in result.error
        assert target.read_text(encoding="utf-8") == original

    def test_upsert_osi_metrics_validates_metric_schema_before_writing(self, tmp_path, osi_schema_validator):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        original = "version: 0.3.0.dev0\nname: sales\ndatasets:\n  - name: orders\n    source: orders\n"
        target.write_text(original, encoding="utf-8")
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=_bound_state(target),
        )
        osi_schema_validator.return_value = "metric expression is required"

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(
            str(target.relative_to(tmp_path)),
            json.dumps([{"name": "revenue"}]),
        )

        assert result.success == 0
        assert "Invalid OSI metric update" in result.error
        assert target.read_text(encoding="utf-8") == original

    def test_upsert_osi_metrics_serializes_concurrent_tool_instances(self, tmp_path, osi_schema_validator):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text(
            "version: 0.3.0.dev0\nname: sales\ndatasets:\n  - name: orders\n    source: orders\n",
            encoding="utf-8",
        )
        target_state = _bound_state(target)
        tools = [
            SemanticModelFilesystemTools(
                root_path=str(tmp_path),
                current_node="semantic_modeling",
                osi_target_state=target_state,
            ),
            SemanticModelFilesystemTools(
                root_path=str(tmp_path),
                current_node="semantic_modeling",
                osi_target_state=target_state,
            ),
        ]
        relative_path = str(target.relative_to(tmp_path))
        second_started = threading.Event()

        def upsert_from_second_tool():
            second_started.set()
            return SemanticModelEditingTools(tools[1].workspace).upsert_osi_metrics(
                relative_path, json.dumps([_osi_metric("order_count", "COUNT(*)")])
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            with semantic_artifact_lock(target):
                second_result = executor.submit(upsert_from_second_tool)
                assert second_started.wait(timeout=1)
                assert not second_result.done()
            results = [
                second_result.result(),
                SemanticModelEditingTools(tools[0].workspace).upsert_osi_metrics(
                    relative_path, json.dumps([_osi_metric("revenue", "SUM(amount)")])
                ),
            ]

        assert all(result.success == 1 for result in results)
        metrics = yaml.safe_load(target.read_text(encoding="utf-8"))["metrics"]
        assert {metric["name"] for metric in metrics} == {"revenue", "order_count"}

    def test_upsert_osi_metrics_requires_existing_model(self, tmp_path):
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
        )

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(
            "subject/semantic_models/warehouse/sales.yml",
            json.dumps([_osi_metric("revenue", "SUM(amount)")]),
        )

        assert result.success == 0
        assert result.result["code"] == "semantic_model_required"

    def test_upsert_osi_metrics_rejects_path_other_than_bound_target(self, tmp_path):
        model_dir = tmp_path / "subject" / "semantic_models" / "warehouse"
        selected = model_dir / "selected.yml"
        other = model_dir / "other.yml"
        for path, name in ((selected, "selected"), (other, "other")):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"'name: '{name}\n    datasets: []\n", encoding="utf-8")
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=_bound_state(selected, "selected"),
        )

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(
            str(other.relative_to(tmp_path)),
            json.dumps([_osi_metric("revenue", "SUM(amount)")]),
        )

        assert not result.success
        assert result.result["code"] == "semantic_model_target_invalid"
        assert "limited to" in result.error

    def test_upsert_osi_metrics_rejects_target_changed_since_bind(self, tmp_path):
        target = tmp_path / "subject" / "semantic_models" / "warehouse" / "sales.yml"
        target.parent.mkdir(parents=True)
        target.write_text("name: sales\ndatasets: []\n", encoding="utf-8")
        state = _bound_state(target)
        tool = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            osi_target_state=state,
        )
        target.write_text(target.read_text(encoding="utf-8") + "# external edit\n", encoding="utf-8")

        result = SemanticModelEditingTools(tool.workspace).upsert_osi_metrics(
            str(target.relative_to(tmp_path)),
            json.dumps([_osi_metric("revenue", "SUM(amount)")]),
        )

        assert not result.success
        assert result.result["code"] == "semantic_model_target_invalid"
        assert "changed after selection" in result.error


def test_raw_edit_nested_metrics_preserves_labels_and_qualified_identity(identity_tool):
    from datus.utils.ossie_format import load_osi_yaml

    tool, target, state, _ = identity_tool([])
    original = target.read_text()
    document = yaml.safe_load(original)
    document["datasets"][0]["metrics"] = [dict(_osi_metric("total", "SUM(amount)"), display_name="ON")]
    candidate = yaml.safe_dump(document, sort_keys=False).replace("'ON'", "ON")
    assert tool.edit_file(str(target), original, candidate).success == 1
    assert state.touched_metric_names == ["orders.total"]
    identities = tool.workspace.ensure_metric_uids(str(target))
    assert list(identities) == ["orders.total"]
    assert load_osi_yaml(target.read_bytes())["datasets"][0]["metrics"][0]["display_name"] == "ON"
    assert tool.edit_file(str(target), "'ON'", "001").success == 1
    assert tool.workspace.ensure_metric_uids(str(target)) == identities
    assert load_osi_yaml(target.read_bytes())["datasets"][0]["metrics"][0]["display_name"] == "001"
    before = target.read_bytes()
    assert not tool.edit_file(str(target), "name: total", "name: orders.total").success
    bad = load_osi_yaml(before)
    bad["datasets"][0]["metrics"][0]["nonportable_extensions"][0]["data"]["filter"] = "x"
    rejected = tool.edit_file(str(target), before.decode(), yaml.safe_dump(bad, sort_keys=False))
    assert rejected.success == 0 and "filter" in rejected.error
    assert target.read_bytes() == before
    assert tool.workspace.rollback_failed_authoring()
    assert target.read_text() == original


def test_raw_edit_repairs_dotted_root_without_moving_it(identity_tool):
    tool, target, state, _ = identity_tool([_osi_metric("orders.old", "COUNT(*)")])
    assert tool.edit_file(str(target), "name: orders.old", "name: repaired").success == 1
    assert state.touched_metric_names == ["orders.old", "repaired"]
    assert yaml.safe_load(target.read_bytes())["metrics"][0]["name"] == "repaired"
