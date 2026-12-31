"""Semantic-domain registration and file boundaries for OSI object mutations."""

import inspect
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
from datus.tools.semantic_tools.dosi.authoring import validate_dosi_document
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
    """All real SDK tools reject external targets before parsing or writing."""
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
    dataset = {
        "name": "orders",
        "source": "orders",
        "fields": [field],
        "nonportable_extensions": [{"vendor_name": "DATUS", "data": {"display_name": "Sales orders"}}],
    }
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
    for kind, obj, location in [
        ("datasets", {**dataset, "display_name": "Orders"}, "datasets_json.0.display_name"),
        (
            "datasets",
            {**dataset, "fields": [{**field, "extended_metadata": {"desired_direction": "neutral"}}]},
            "datasets_json.0.fields.0.extended_metadata.desired_direction",
        ),
        (
            "metrics",
            {**metric, "extended_metadata": {"default_aggregation": "sum"}},
            "metrics_json.0.extended_metadata.default_aggregation",
        ),
    ]:
        rejected = await invoke(kind, obj)
        assert rejected["success"] == 0
        (error,) = rejected["result"]["argument_errors"]
        assert (error["parameter"], error["type"]) == (location, "extra_forbidden")
        assert target.read_bytes() == original

    for kind, obj in [("datasets", dataset), ("metrics", metric)]:
        bind()
        result = await invoke(kind, obj)
        # Both bindings must accept the SDK arguments. Only the new native parser can persist these keys.
        if "include_hidden" in inspect.signature(load_binding().Engine.metrics).parameters:
            assert result["success"] == 1, result
            document = yaml.safe_load(target.read_text())
            assert document["datasets"][0]["nonportable_extensions"][0]["data"]["display_name"] == "Sales orders"
            saved = document[kind][0]
            actual, expected = (saved["fields"][0], field) if kind == "datasets" else (saved, metric)
            assert actual["display_name"] == expected["display_name"]
            assert actual["extended_metadata"] == expected["extended_metadata"]
        else:
            assert result["success"] == 0
            assert "parse_error" in result["error"] and "display_name" in result["error"]
            assert result["result"]["written"] is False
            assert target.read_bytes() == original


def _expression(sql, dialect="ANSI_SQL"):
    return {"dialects": [{"dialect": dialect, "expression": sql}]}


@pytest.mark.parametrize("bound_editor", ["0.2.0.dev0"], indirect=True)
def test_delete_metric_uses_the_bound_legacy_revision(bound_editor):
    editor, target, _ = bound_editor

    result = editor.delete_osi_metrics(str(target), ["revenue"])

    assert result.success == 1, result.error
    assert result.result["deleted"] == ["revenue"]
    assert yaml.safe_load(target.read_bytes())["metrics"] == []


def _datus_extension(**payload):
    return [{"vendor_name": "DATUS", "data": json.dumps({"v": datus_extension_version(), **payload})}]


def _derived_metric(name, **derive):
    return {
        "name": name,
        "nonportable_extensions": [
            {"vendor_name": "DATUS", "data": {"v": datus_extension_version(), "derive": derive}}
        ],
    }


@pytest.fixture
def materializing_binding():
    binding = load_binding()
    if not hasattr(binding, "materialize_derived_metric_expressions"):
        pytest.skip("requires a dosi-engine wheel with derive materialization")
    return binding


@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", ["ANSI_SQL", "DUCKDB"])
@pytest.mark.parametrize("bound_editor", [None, "0.2.0.dev0"], indirect=True, ids=["native", "legacy"])
async def test_upsert_materializes_same_batch_filter_and_compose(bound_editor, materializing_binding, dialect):
    editor, target, bind = bound_editor
    document = yaml.safe_load(target.read_text())
    if document["version"] == "0.3.0.dev0" and dialect == "ANSI_SQL":
        document["metrics"].append({"name": "unrelated", "expression": _expression("COUNT(*)", "DUCKDB")})
        target.write_text(yaml.safe_dump(document))
        bind()
    tool = next(tool for tool in editor.available_tools() if tool.name == "upsert_osi_metrics")
    # List dependents first and introduce their base in this call.
    doubled = _derived_metric("double_positive", type="compose", expr="positive * 2")
    positive = _derived_metric("positive", type="filter", base="gross", where="orders.amount > 0")
    args = json.dumps(
        {
            "path": str(target),
            "metrics_json": [
                doubled,
                {**positive, "expression": None},
                {"name": "gross", "expression": _expression("SUM(orders.amount)", dialect)},
            ],
        }
    )
    result = await tool.on_invoke_tool(None, args)
    assert result["success"] == 1, result["error"]
    assert result["result"]["materialized_metrics"] == ["double_positive", "positive"]
    original = target.read_bytes()
    validation = materializing_binding.validate(original.decode())
    assert validation["valid"], validation
    persisted = yaml.safe_load(original)
    assert persisted["version"] == "0.3.0.dev0"
    metrics = {metric["name"]: metric for metric in persisted["metrics"]}
    filtered_sql = "SUM(CASE WHEN orders.amount > 0 THEN orders.amount END)"
    for name, expected_sql in {"positive": filtered_sql, "double_positive": f"{filtered_sql} * 2"}.items():
        expression = metrics[name]["expression"]
        expected = (
            {"sql": expected_sql}
            if dialect == "ANSI_SQL"
            else {"nonportable_dialects": [{"dialect": dialect, "expression": expected_sql}]}
        )
        assert expression == expected

    retry = await tool.on_invoke_tool(None, args)
    assert retry["success"] == 1, retry["error"]
    assert retry["result"]["unchanged"] == ["double_positive", "positive", "gross"]
    assert target.read_bytes() == original

    persisted_uids = {
        name: metrics[name]["nonportable_extensions"][0]["data"]["uid"]
        for name in ("double_positive", "positive", "gross")
    }
    assert set(prepare_metric_uids(persisted)) == metrics.keys() - persisted_uids.keys()
    assert {name: metric_uid(metrics[name]) for name in persisted_uids} == persisted_uids
    assert len({metric_uid(metric) for metric in metrics.values()} - {""}) == len(metrics)
    validate_dosi_document(persisted)


@pytest.mark.parametrize("stage", ["window", "lod"])
@pytest.mark.parametrize("bound_editor", ["0.2.0.dev0"], indirect=True)
def test_upsert_requires_expression_for_derive_reading_indirect_stage(bound_editor, materializing_binding, stage):
    editor, target, bind = bound_editor
    document = yaml.safe_load(target.read_text())
    if stage == "window":
        staged = {
            "name": "staged",
            "expression": _expression("SUM(orders.amount)"),
            "custom_extensions": _datus_extension(
                window={"base": "revenue", "rank": {"function": "rank", "order": {"by": "value", "direction": "desc"}}}
            ),
        }
        expected = "reads window staged"
    else:
        document["datasets"][0]["fields"].append(
            {
                "name": "fixed_amount",
                "expression": _expression("SUM(orders.amount)"),
                "custom_extensions": _datus_extension(lod={"expr": "fixed(revenue, orders.amount)"}),
            }
        )
        staged = {"name": "staged", "expression": _expression("AVG(orders.fixed_amount)")}
        expected = "reads lod orders.fixed_amount"
    target.write_text(yaml.safe_dump(document))
    bind()
    original = target.read_bytes()
    derived = _derived_metric("uses_stage", type="compose", expr="staged + revenue")
    result = editor.upsert_osi_metrics(str(target), [staged, derived])
    assert result.success == 0
    assert result.result["written"] is False
    assert "metric 'uses_stage'" in result.error
    assert expected in result.error
    assert "Supply expression explicitly" in result.error
    assert target.read_bytes() == original

    derived["expression"] = _expression(f"{staged['expression']['dialects'][0]['expression']} + SUM(orders.amount)")
    explicit = editor.upsert_osi_metrics(str(target), [staged, derived])
    assert explicit.success == 1, explicit.error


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


def test_upsert_names_stale_downstream_metric_and_accepts_batch_repair(bound_editor, materializing_binding):
    editor, target, _ = bound_editor
    dependent = _derived_metric("double_revenue", type="compose", expr="revenue * 2")
    initial = editor.upsert_osi_metrics(
        str(target), [{**dependent, "expression": _expression("SUM(orders.amount) * 2")}]
    )
    assert initial.success == 1, initial.error
    original = target.read_bytes()
    base = {"name": "revenue", "expression": _expression("SUM(orders.amount * 3)")}
    new_dependent = _derived_metric("quadruple_revenue", type="compose", expr="double_revenue * 2")
    for edits in ([base], [base, new_dependent]):
        rejected = editor.upsert_osi_metrics(str(target), edits)
        assert rejected.success == 0
        assert rejected.result["written"] is False
        assert "metric 'double_revenue'" in rejected.error
        assert "derive_expression_mismatch" in rejected.error
        assert "same upsert_osi_metrics batch with expression omitted" in rejected.error
        assert "Supply expression explicitly" not in rejected.error
        assert target.read_bytes() == original

    repaired = editor.upsert_osi_metrics(str(target), [base, dependent, new_dependent])
    assert repaired.success == 1, repaired.error
    assert repaired.result["materialized_metrics"] == ["double_revenue", "quadruple_revenue"]
    validation = materializing_binding.validate(target.read_text())
    assert validation["valid"], validation
    assert yaml.safe_load(target.read_text())["metrics"][1]["expression"] == {"sql": "SUM(orders.amount * 3) * 2"}


def test_upsert_requires_expression_for_base_metrics(bound_editor):
    editor, target, _ = bound_editor
    original = target.read_bytes()
    rejected = editor.upsert_osi_metrics(str(target), [{"name": "another_base"}])
    assert rejected.success == 0
    assert rejected.result["written"] is False
    assert "expression" in rejected.error
    assert target.read_bytes() == original


def test_upsert_surfaces_materialization_target_diagnostic(bound_editor, materializing_binding):
    editor, target, _ = bound_editor
    original = target.read_bytes()
    base = {"name": "revenue", "expression": _expression("SUM(orders.amount)", "GREENPLUM")}
    dependent = _derived_metric("double_revenue", type="compose", expr="revenue * 2")
    rejected = editor.upsert_osi_metrics(str(target), [base, dependent])
    assert rejected.success == 0
    assert "unsupported_materialization_dialect" in rejected.error
    assert target.read_bytes() == original


def test_upsert_reports_missing_engine_materialization_api(bound_editor, monkeypatch):
    editor, target, _ = bound_editor
    monkeypatch.delattr(load_binding(), "materialize_derived_metric_expressions", raising=False)
    original = target.read_bytes()
    metric = _derived_metric("double_revenue", type="compose", expr="revenue * 2")
    result = editor.upsert_osi_metrics(str(target), [metric])
    assert result.success == 0
    assert "dosi-engine does not expose materialize_derived_metric_expressions" in result.error
    assert "supply expression explicitly" in result.error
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "profile,override,expected",
    [
        ("normal", None, "ask"),
        ("auto", None, "ask"),
        ("dangerous", None, "allow"),
        ("auto", "allow", "allow"),
        ("dangerous", "deny", "deny"),
    ],
)
async def test_whole_model_deletion_honors_internal_path_rules(file_context, profile, override, expected):
    editor = SemanticModelEditingTools(file_context.workspace)
    tool = next(tool for tool in editor.available_tools() if tool.name == "delete_osi_semantic_model")
    registry = ToolRegistry()
    registry.register_tools("semantic_tools", [tool])
    config = (
        get_profile(profile)
        if not override
        else PermissionConfig(rules=[PermissionRule(tool="semantic_tools", pattern=tool.name, permission=override)])
    )
    manager = PermissionManager(global_config=config, active_profile=profile)
    assert manager.check_permission("semantic_tools", tool.name, "semantic_modeling") == expected
    hooks = PermissionHooks(
        SimpleNamespace(request=AsyncMock()),
        manager,
        "semantic_modeling",
        registry,
        fs_policy=FilesystemPolicy(root_path=file_context._root_resolved, current_node="semantic_modeling"),
        non_interactive=True,
    )
    ctx = SimpleNamespace(tool_arguments='{"path":"model.yml"}')
    if expected == "allow":
        await hooks.on_tool_start(ctx, None, tool)
    else:
        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(ctx, None, tool)


@pytest.mark.asyncio
async def test_local_metric_tools_keep_owners_and_dataset_edits_disjoint(bound_editor):
    editor, target, bind = bound_editor
    tools = {tool.name: tool for tool in editor.available_tools()}

    async def invoke(name, **kwargs):
        return await tools[name].on_invoke_tool(None, json.dumps({"path": target.name, **kwargs}))

    local = {"name": "total", "expression": {"sql": "SUM(amount)"}, "display_name": "ON"}
    args = {"metrics_json": [local], "dataset": "orders"}
    assert (await invoke("upsert_osi_metrics", **args))["result"]["created"] == ["orders.total"]
    assert (await invoke("upsert_osi_metrics", **args))["result"]["unchanged"] == ["orders.total"]
    dataset = yaml.safe_load(target.read_text())["datasets"][0]
    assert (await invoke("upsert_osi_datasets", datasets_json=[dataset]))["result"]["unchanged"] == ["orders"]
    saved = target.read_bytes()
    for change in [
        {"dataset": "absent", "metrics_json": [local]},
        {"metrics_json": [dict(local, name="orders.total")]},
    ]:
        assert not (await invoke("upsert_osi_metrics", **change))["success"]
    for replacement in [dict(dataset, metrics=[]), dict(dataset, name="returns")]:
        rejected = await invoke("upsert_osi_datasets", datasets_json=[replacement])
        assert not rejected["success"] and "upsert_osi_metrics" in rejected["error"]
    assert target.read_bytes() == saved
    existing = dataset.pop("metrics")
    assert (await invoke("upsert_osi_datasets", datasets_json=[dict(dataset, description="Details")]))["success"]
    assert yaml.safe_load(target.read_text())["datasets"][0]["metrics"] == existing
    result = await invoke("delete_osi_metrics", metric_names=["ORDERS.Total"])
    assert result["result"]["deleted"] == ["orders.total"]
    assert result["result"]["remaining"] == ["revenue"]
    assert editor.workspace.target_state.touched_metric_names == ["orders.total"]


@pytest.mark.parametrize("key", ["derive", "window", "lod", "fill_nulls_with", "time_dimension", "filter", "params"])
def test_local_metric_unsupported_execution_data_never_reaches_disk(bound_editor, key):
    editor, target, _ = bound_editor
    old = target.read_bytes()
    metric = {
        "name": "total",
        "expression": {"sql": "SUM(amount)"},
        "nonportable_extensions": [{"vendor_name": "DATUS", "data": {key: 0}}],
    }
    result = editor.upsert_osi_metrics(target.name, [metric], dataset="orders")
    assert not result.success and key in result.error and "dataset-scoped" in result.error
    assert target.read_bytes() == old


def test_dataset_deletion_records_only_removed_local_metrics(bound_editor):
    editor, target, bind = bound_editor
    model = yaml.safe_load(target.read_text())
    local = [{"name": "count", "expression": {"sql": "COUNT(*)"}}]
    model["datasets"][0]["metrics"] = local
    model["datasets"].append({"name": "returns", "source": "returns", "metrics": local})
    target.write_text(yaml.safe_dump(model))
    bind()
    deleted = editor.delete_osi_datasets(target.name, ["Returns"])
    assert deleted.success == 1, deleted.error
    assert editor.workspace.target_state.touched_metric_names == ["returns.count"]
    assert yaml.safe_load(target.read_text())["datasets"][0]["metrics"] == local


@pytest.mark.parametrize("dataset, expected", [(" orders ", "orders.total"), ("   ", "total")])
def test_metric_upsert_trims_dataset_selector(bound_editor, dataset, expected):
    editor, target, _ = bound_editor
    metric = {"name": "total", "expression": {"sql": "COUNT(*)"}}
    result = editor.upsert_osi_metrics(target.name, [metric], dataset=dataset)
    assert result.success == 1, result.error
    assert result.result["created"] == [expected]
    assert editor.workspace.target_state.touched_metric_names == [expected]
    model = yaml.safe_load(target.read_text())
    owner = model["datasets"][0] if dataset.strip() else model
    assert owner["metrics"][-1]["name"] == "total"


@pytest.mark.parametrize("datasets", [None, 42, {"name": "orders"}])
def test_metric_upsert_rejects_malformed_datasets_without_writing(bound_editor, datasets):
    editor, target, bind = bound_editor
    model = yaml.safe_load(target.read_text())
    model["datasets"] = datasets
    target.write_text(yaml.safe_dump(model))
    bind()
    original = target.read_bytes()
    result = editor.upsert_osi_metrics(
        target.name, [{"name": "total", "expression": {"sql": "COUNT(*)"}}], dataset="orders"
    )
    assert result.success == 0 and "datasets must be a list" in result.error
    assert target.read_bytes() == original


def test_empty_metrics_on_dataset_without_metrics_preserves_yaml(bound_editor):
    editor, target, _ = bound_editor
    original = target.read_bytes()
    dataset = yaml.safe_load(original)["datasets"][0]
    result = editor.upsert_osi_datasets(target.name, [dict(dataset, metrics=[])])
    assert result.success == 1, result.error
    assert result.result["unchanged"] == ["orders"]
    assert result.result["updated"] == []
    assert target.read_bytes() == original
