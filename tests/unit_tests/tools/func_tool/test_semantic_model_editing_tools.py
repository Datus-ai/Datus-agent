"""Semantic-domain registration and file boundaries for OSI object mutations."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from datus.tools.func_tool.filesystem_tools import FilesystemFuncTool
from datus.tools.func_tool.semantic_model_editing_tools import SemanticModelEditingTools
from datus.tools.func_tool.semantic_model_filesystem_tools import SemanticModelFilesystemTools
from datus.tools.permission.permission_config import PermissionConfig, PermissionRule
from datus.tools.permission.permission_hooks import FilesystemPolicy, PermissionDeniedException, PermissionHooks
from datus.tools.permission.permission_manager import PermissionManager
from datus.tools.permission.profiles import get_profile
from datus.tools.registry.contracts import ToolDefinitionError, clone_registered_tool, tool_definition
from datus.tools.registry.tool_registry import ToolRegistry
from datus.tools.semantic_tools.dosi.engine import datus_extension_version, load_binding
from datus.tools.semantic_tools.metric_identity import metric_uid, prepare_metric_uids


@pytest.fixture
def file_context(tmp_path):
    """Give both providers the same isolated working root."""
    root = tmp_path / "project"
    root.mkdir()
    return SemanticModelFilesystemTools(root_path=str(root), strict=True)


@pytest.mark.asyncio
async def test_each_semantic_edit_keeps_strict_file_boundaries(file_context, tmp_path):
    """All four real SDK tools reject external targets before parsing or writing."""
    target = tmp_path / "outside.yml"
    target.write_text("name: untouched\n")
    editor = SemanticModelEditingTools(file_context.workspace)
    for tool in editor.available_tools():
        definition = tool_definition(tool)
        assert definition.tool_id == f"semantic_tools.{tool.name}"
        assert definition.access == "write"
        assert definition.direct_call is False
        args = dict(path=str(target), datasets_json=[], metrics_json=[], metric_names=[], dataset_names=[])
        args = {key: value for key, value in args.items() if key in tool.params_json_schema["properties"]}
        result = await tool.on_invoke_tool(None, json.dumps(args))
        assert result["success"] == 0
        assert target.read_text() == "name: untouched\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", ["normal", "auto", "dangerous"])
async def test_semantic_edits_cannot_escape_workflow_root(file_context, tmp_path, profile):
    """Moving families must retain the EXTERNAL non-interactive gate."""
    registry = ToolRegistry()
    tools = SemanticModelEditingTools(file_context.workspace).available_tools()
    registry.register_tools("semantic_tools", tools)
    broker = SimpleNamespace(request=AsyncMock())
    manager = PermissionManager(global_config=get_profile(profile), active_profile=profile)
    hooks = PermissionHooks(
        broker,
        manager,
        "semantic_modeling",
        registry,
        fs_policy=FilesystemPolicy(root_path=file_context._root_resolved, current_node="semantic_modeling"),
        non_interactive=True,
    )
    for tool in tools:
        ctx = SimpleNamespace(tool_arguments=json.dumps({"path": str(tmp_path / "outside.yml")}))
        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(ctx, None, tool)
    broker.request.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", ["normal", "auto"])
async def test_object_deletes_still_require_confirmation(file_context, profile):
    """A semantic domain does not convert object deletion into an internal-path bypass."""
    tools = SemanticModelEditingTools(file_context.workspace).available_tools()
    registry = ToolRegistry()
    registry.register_tools("semantic_tools", tools)
    broker = SimpleNamespace(request=AsyncMock(return_value=[["y"]]))
    manager = PermissionManager(global_config=get_profile(profile), active_profile=profile)
    hooks = PermissionHooks(
        broker,
        manager,
        "semantic_modeling",
        registry,
        fs_policy=FilesystemPolicy(root_path=file_context._root_resolved, current_node="semantic_modeling"),
    )
    for tool in tools:
        before = broker.request.await_count
        await hooks.on_tool_start(SimpleNamespace(tool_arguments='{"path":"model.yml"}'), None, tool)
        expected = tool.name.startswith("delete_") or profile == "normal"
        assert broker.request.await_count - before == int(expected)


@pytest.mark.asyncio
async def test_restricted_host_denial_precedes_semantic_file_bypass(file_context):
    """Even AUTO cannot restore an explicitly denied semantic mutation."""
    tools = SemanticModelEditingTools(file_context.workspace).available_tools()
    registry = ToolRegistry()
    registry.register_tools("semantic_tools", tools)
    config = PermissionConfig(rules=[PermissionRule(tool="semantic_tools", pattern="*", permission="deny")])
    manager = PermissionManager(global_config=config, active_profile="auto")
    broker = SimpleNamespace(request=AsyncMock())
    hooks = PermissionHooks(
        broker,
        manager,
        "semantic_modeling",
        registry,
        fs_policy=FilesystemPolicy(root_path=file_context._root_resolved, current_node="semantic_modeling"),
        enforce_method_denials=True,
    )
    for tool in tools:
        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(SimpleNamespace(tool_arguments='{"path":"model.yml"}'), None, tool)
    broker.request.assert_not_called()


@pytest.mark.asyncio
async def test_real_file_operations_keep_their_names_without_legacy_alias(tmp_path):
    """Write/edit/delete remain callable; renaming write_file to create_file is rejected."""
    filesystem = FilesystemFuncTool(root_path=str(tmp_path))
    tools = {tool.name: tool for tool in filesystem.available_tools()}
    for name in ("write_file", "edit_file", "delete_file"):
        definition = tool_definition(tools[name])
        assert definition.tool_id == f"filesystem_tools.{name}"
        assert definition.direct_call is False
    with pytest.raises(ToolDefinitionError):
        clone_registered_tool(tools["write_file"], name="create_file")
    assert (await tools["write_file"].on_invoke_tool(None, '{"path":"probe.txt","content":"before"}'))["success"] == 1
    assert (
        await tools["edit_file"].on_invoke_tool(None, '{"path":"probe.txt","old_string":"before","new_string":"after"}')
    )["success"] == 1
    assert (tmp_path / "probe.txt").read_text() == "after"
    assert (await tools["delete_file"].on_invoke_tool(None, '{"path":"probe.txt"}'))["success"] == 1
    assert not (tmp_path / "probe.txt").exists()


@pytest.fixture
def bound_editor(tmp_path, request):
    """Bind real file revision tracking before testing input and persistence failures."""
    import hashlib

    from datus.tools.func_tool.osi_target_tools import OsiSemanticModelTargetState

    document = {
        "version": getattr(request, "param", None) or "0.3.0.dev0",
        "name": "sales",
        "datasets": [
            {
                "name": "orders",
                "source": "orders",
                "fields": [{"name": "amount", "expression": _expression("amount")}],
            }
        ],
        "metrics": [
            {
                "name": "revenue",
                "description": "Revenue",
                "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "SUM(orders.amount)"}]},
            }
        ],
    }
    target = tmp_path / "model.yml"
    target.write_text(yaml.safe_dump(document))
    state = OsiSemanticModelTargetState()

    def bind():
        """Bind the current bytes as the selected authoring revision."""
        state.select(
            {
                "semantic_model_name": "sales",
                "semantic_model_file": "model.yml",
                "absolute_path": str(target),
                "artifact_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            },
            mode="bound",
        )

    bind()
    filesystem = SemanticModelFilesystemTools(root_path=str(tmp_path), osi_target_state=state)
    return SemanticModelEditingTools(filesystem.workspace), target, bind


@pytest.mark.asyncio
async def test_metadata_is_checked_on_the_declaring_object(bound_editor):
    editor, target, bind = bound_editor
    tools = {tool.name: tool for tool in editor.available_tools()}
    field = {
        "name": "amount",
        "expression": {"sql": "amount"},
        "display_name": "Order amount",
        "extended_metadata": {
            "default_aggregation": "sum",
            "default_time_granularity": "auto",
            "hidden": False,
            "group_labels": ["Money"],
        },
    }
    dataset = {"name": "orders", "source": "orders", "fields": [field]}
    metric = {
        "name": "revenue",
        "expression": {"sql": "SUM(orders.amount)"},
        "display_name": "Revenue",
        "extended_metadata": {"desired_direction": "higher_is_better", "hidden": True, "group_labels": ["Sales"]},
    }

    async def invoke(kind, value):
        args = {"path": str(target), f"{kind}_json": [value]}
        return await tools[f"upsert_osi_{kind}"].on_invoke_tool(None, json.dumps(args))

    original = target.read_bytes()
    for kind, obj, key in [
        ("datasets", {**dataset, "display_name": "Orders"}, "display_name"),
        (
            "datasets",
            {**dataset, "fields": [{**field, "extended_metadata": {"desired_direction": "neutral"}}]},
            "desired_direction",
        ),
        ("metrics", {**metric, "extended_metadata": {"default_aggregation": "sum"}}, "default_aggregation"),
    ]:
        rejected = await invoke(kind, obj)
        assert rejected["success"] == 0
        assert key in rejected["error"]
        assert rejected["result"]["written"] is False
        assert target.read_bytes() == original

    for kind, obj in [("datasets", dataset), ("metrics", metric)]:
        bind()
        result = await invoke(kind, obj)
        assert result["success"] == 1, result
        saved = yaml.safe_load(target.read_text())[kind][0]
        actual, expected = (saved["fields"][0], field) if kind == "datasets" else (saved, metric)
        assert actual["display_name"] == expected["display_name"]
        assert actual["extended_metadata"] == expected["extended_metadata"]


OWN_METRICS = [
    {
        "name": "largest",
        "expression": {"sql": "MAX(amount)"},
        "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"uid": "tz4a98xxat96iws9zmbrgj3a"}}],
    }
]


@pytest.mark.parametrize(
    "given, written",
    [
        ({}, True),
        ({"metrics": OWN_METRICS}, True),
        ({"metrics": []}, False),
        ({"metrics": None}, False),
        ({"metrics": [{"name": "largest", "expression": {"sql": "MAX(amount)"}}]}, False),
        ({"metrics": [*OWN_METRICS, {"name": "smallest", "expression": {"sql": "MIN(amount)"}}]}, False),
    ],
    ids=["left out", "the same", "none", "null", "without the uid", "one more"],
)
def test_a_dataset_edit_keeps_the_metrics_the_dataset_has_of_its_own(bound_editor, given, written):
    editor, target, bind = bound_editor
    document = yaml.safe_load(target.read_text())
    document["datasets"][0]["metrics"] = OWN_METRICS
    target.write_text(yaml.safe_dump(document))
    bind()
    original = target.read_bytes()

    dataset = {key: value for key, value in document["datasets"][0].items() if key != "metrics"}
    result = editor.upsert_osi_datasets(str(target), [{**dataset, "description": "Orders", **given}])

    assert bool(result.success) == written, result.error
    saved = yaml.safe_load(target.read_text())["datasets"][0]
    assert saved["metrics"] == OWN_METRICS
    assert saved.get("description") == ("Orders" if written else None)
    assert (target.read_bytes() == original) != written
    assert ("Leave the key out" in (result.error or "")) != written


def test_a_new_dataset_is_written_without_metrics_of_its_own(bound_editor):
    editor, target, _ = bound_editor
    original = target.read_bytes()
    dataset = {"name": "refunds", "source": "refunds", "fields": [{"name": "amount", "expression": {"sql": "amount"}}]}
    assert editor.upsert_osi_datasets(str(target), [{**dataset, "metrics": OWN_METRICS}]).success == 0
    assert target.read_bytes() == original
    assert editor.upsert_osi_datasets(str(target), [{**dataset, "metrics": []}]).success == 1
    assert "metrics" not in yaml.safe_load(target.read_text())["datasets"][1]


def _expression(sql, dialect="ANSI_SQL"):
    return {"dialects": [{"dialect": dialect, "expression": sql}]}


@pytest.mark.parametrize("bound_editor", ["0.2.0.dev0"], indirect=True)
def test_delete_metric_uses_the_bound_legacy_revision(bound_editor):
    editor, target, _ = bound_editor

    result = editor.delete_osi_metrics(str(target), ["revenue"])

    assert result.success == 1, result.error
    assert result.result["deleted"] == ["revenue"]
    assert yaml.safe_load(target.read_bytes())["metrics"] == []


def _derived_metric(name, **derive):
    return {
        "name": name,
        "nonportable_extensions": [
            {"vendor_name": "DATUS", "data": {"v": datus_extension_version(), "derive": derive}}
        ],
    }


def _model_errors(model_text):
    """What the engine's ``validate`` tool answers about ``model_text``."""
    binding = load_binding()
    result = binding.Workspace(".no-models/*.yml").call_tool(
        "validate", {"model_text": model_text}, context=binding.ToolContext(policy_required=False)
    )
    return result.text


@pytest.mark.asyncio
@pytest.mark.parametrize("bound_editor", [None, "0.2.0.dev0"], indirect=True, ids=["native", "legacy"])
async def test_upsert_writes_metrics_that_read_each_other_as_given(bound_editor):
    editor, target, _ = bound_editor
    tool = next(tool for tool in editor.available_tools() if tool.name == "upsert_osi_metrics")
    # The metric that reads the others comes first, and what it reads is new in this call.
    incoming = [
        {"name": "positive_share", "expression": {"sql": "AGG(positive) / AGG(gross)"}},
        {"name": "positive", "expression": {"sql": "AGG(gross) FILTER (WHERE orders.amount > 0)"}},
        {"name": "gross", "expression": {"sql": "SUM(orders.amount)"}},
    ]
    args = json.dumps({"path": str(target), "metrics_json": incoming})
    result = await tool.on_invoke_tool(None, args)
    assert result["success"] == 1, result["error"]
    assert result["result"]["created"] == [metric["name"] for metric in incoming]
    original = target.read_bytes()
    assert _model_errors(original.decode()) == "valid"
    persisted = yaml.safe_load(original)
    assert persisted["version"] == "0.3.0.dev0"
    metrics = {metric["name"]: metric for metric in persisted["metrics"]}
    assert [metrics[metric["name"]]["expression"] for metric in incoming] == [m["expression"] for m in incoming]

    retry = await tool.on_invoke_tool(None, args)
    assert retry["success"] == 1, retry["error"]
    assert retry["result"]["unchanged"] == [metric["name"] for metric in incoming]
    assert target.read_bytes() == original

    given = {metric["name"] for metric in incoming}
    persisted_uids = {name: metric_uid(metrics[name]) for name in given}
    assert "" not in persisted_uids.values()
    assert set(prepare_metric_uids(persisted)) == metrics.keys() - given
    assert {name: metric_uid(metrics[name]) for name in given} == persisted_uids
    assert len({metric_uid(metric) for metric in metrics.values()} - {""}) == len(metrics)


def test_a_rejected_edit_answers_in_the_words_of_the_engine(bound_editor):
    """The agent repairs from the text the ``validate`` tool gives, its fixes included."""
    editor, target, _ = bound_editor
    original = target.read_bytes()
    metric = {
        "name": "month_to_date",
        "expression": {"sql": "SUM(orders.amount)"},
        "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"grain_to_date": "month"}}],
    }

    rejected = editor.upsert_osi_metrics(str(target), [metric])

    assert rejected.success == 0
    assert "fix: " in rejected.error
    document = yaml.safe_load(original)
    document["metrics"].append(metric)
    assert _model_errors(yaml.safe_dump(document, sort_keys=False)) in rejected.error
    assert target.read_bytes() == original


@pytest.mark.parametrize(
    "method,valid",
    [
        ("upsert_osi_datasets", {"name": "customers", "source": "customers"}),
        ("upsert_osi_metrics", {"name": "order_count", "expression": {"sql": "COUNT(orders.amount)"}}),
    ],
)
def test_one_object_with_an_unknown_key_keeps_the_whole_batch_from_the_file(bound_editor, method, valid):
    editor, target, _ = bound_editor
    original = target.read_bytes()

    result = getattr(editor, method)(str(target), [valid, {**valid, "name": "second", "action": "create"}])

    assert result.success == 0
    assert result.result["written"] is False
    assert "action" in result.error
    assert target.read_bytes() == original
    editor.workspace.target_state.require_selected_revision(target)


@pytest.mark.parametrize("second_dialect", [False, True], ids=["first-dialect", "second-dialect"])
def test_upsert_rejects_an_explicit_derive_expression_conflict_atomically(bound_editor, second_dialect):
    editor, target, _ = bound_editor
    original = target.read_bytes()
    conflicting = _derived_metric("double_revenue", type="compose", expr="revenue * 2")
    conflicting["expression"] = _expression("SUM(orders.amount)")
    if second_dialect:
        conflicting["expression"] = {
            "dialects": [
                {"dialect": "DUCKDB", "expression": "SUM(orders.amount) * 2"},
                {"dialect": "POSTGRESQL", "expression": "SUM(orders.amount)"},
            ],
        }
    valid = {"name": "order_count", "expression": _expression("COUNT(*)")}
    result = editor.upsert_osi_metrics(str(target), [valid, conflicting])
    assert result.success == 0
    assert result.result["written"] is False
    assert "metric 'double_revenue'" in result.error
    assert "derive_expression_mismatch" in result.error
    assert target.read_bytes() == original


def test_upsert_requires_expression_for_base_metrics(bound_editor):
    editor, target, _ = bound_editor
    original = target.read_bytes()
    rejected = editor.upsert_osi_metrics(str(target), [{"name": "another_base"}])
    assert rejected.success == 0
    assert rejected.result["written"] is False
    assert "expression" in rejected.error
    assert target.read_bytes() == original


@pytest.mark.parametrize(
    "method,parameter,payload,message",
    [
        ("upsert_osi_datasets", "datasets_json", [], "non-empty"),
        ("upsert_osi_datasets", "datasets_json", [42], "JSON object"),
        ("upsert_osi_datasets", "datasets_json", [{}], "name is required"),
        ("upsert_osi_datasets", "datasets_json", [{"name": "a"}, {"name": "a"}], "duplicate"),
        ("upsert_osi_metrics", "metrics_json", [], "non-empty"),
        ("upsert_osi_metrics", "metrics_json", [42], "JSON object"),
        ("upsert_osi_metrics", "metrics_json", [{}], "name is required"),
        ("upsert_osi_metrics", "metrics_json", [{"name": "a"}, {"name": "a"}], "duplicate"),
        ("delete_osi_datasets", "dataset_names", "orders", "JSON array"),
        ("delete_osi_datasets", "dataset_names", [" "], "non-empty"),
        ("delete_osi_metrics", "metric_names", "revenue", "list"),
        ("delete_osi_metrics", "metric_names", [" "], "non-empty"),
    ],
)
def test_malformed_objects_never_mutate_the_bound_model(bound_editor, method, parameter, payload, message):
    """Bad object batches are rejected before revision or file state can change."""
    editor, target, _ = bound_editor
    original = target.read_bytes()
    result = getattr(editor, method)(str(target), **{parameter: payload})
    assert result.success == 0 and message.lower() in result.error.lower()
    assert target.read_bytes() == original
    editor.workspace.target_state.require_current_revision(target)


@pytest.mark.parametrize(
    "method,parameter,payload",
    [
        ("upsert_osi_datasets", "datasets_json", [{"name": "orders", "source": "new_orders"}]),
        (
            "upsert_osi_metrics",
            "metrics_json",
            [
                {
                    "name": "revenue",
                    "description": "Revenue",
                    "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "COUNT(*)"}]},
                }
            ],
        ),
        ("delete_osi_datasets", "dataset_names", ["orders"]),
        ("delete_osi_metrics", "metric_names", ["revenue"]),
    ],
)
@pytest.mark.parametrize(
    "content",
    [b"[]\n", b"name: sales\n", b"version: 0.3.0.dev0\ndatasets: wrong\nmetrics: wrong\n", b"[unclosed", b"\xff"],
)
def test_corrupt_models_are_preserved_for_repair(bound_editor, method, parameter, payload, content):
    """Invalid existing documents must not be silently replaced by a valid batch."""
    editor, target, bind = bound_editor
    target.write_bytes(content)
    bind()
    result = getattr(editor, method)(str(target), **{parameter: payload})
    assert result.success == 0
    assert any(word in result.error for word in ("load", "root", "datasets", "metrics", "model"))
    assert target.read_bytes() == content


@pytest.mark.parametrize(
    "method,parameter,payload",
    [
        ("upsert_osi_datasets", "datasets_json", [{"name": "orders", "source": "new_orders"}]),
        (
            "upsert_osi_metrics",
            "metrics_json",
            [
                {
                    "name": "revenue",
                    "description": "Revenue",
                    "expression": {"dialects": [{"dialect": "ANSI_SQL", "expression": "COUNT(*)"}]},
                }
            ],
        ),
        ("delete_osi_datasets", "dataset_names", ["orders"]),
        ("delete_osi_metrics", "metric_names", ["revenue"]),
    ],
)
def test_disk_errors_preserve_the_original_revision(bound_editor, monkeypatch, method, parameter, payload):
    """A failed atomic write reports failure without publishing a new revision."""
    editor, target, _ = bound_editor
    original = target.read_bytes()
    monkeypatch.setattr(editor.workspace, "validate_document", lambda _: None)

    def fail_write(*_args):
        """Simulate an unavailable disk at the atomic commit boundary."""
        raise OSError("disk full")

    monkeypatch.setattr("datus.tools.func_tool.semantic_model_editing_tools.atomic_write_text", fail_write)
    result = getattr(editor, method)(str(target), **{parameter: payload})
    assert result.success == 0 and "disk full" in result.error
    assert target.read_bytes() == original
    editor.workspace.target_state.require_current_revision(target)
