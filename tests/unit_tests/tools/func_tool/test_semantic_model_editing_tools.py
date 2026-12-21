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


def _expression(sql, dialect="ANSI_SQL"):
    return {"dialects": [{"dialect": dialect, "expression": sql}]}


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
        expected = {"sql": expected_sql} if dialect == "ANSI_SQL" else _expression(expected_sql, dialect)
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
        expected = "uses window"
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


@pytest.fixture
def planned_editor(tmp_path, monkeypatch):
    """A planned new model, on an engine that parses decimal column types."""
    from datus.tools.func_tool.osi_target_tools import OsiSemanticModelTargetState
    from datus.tools.semantic_tools.dosi import source_semantics

    real = load_binding()
    engine = SimpleNamespace(
        DATUS_EXT={**real.DATUS_EXT, "keys": [*real.DATUS_EXT["keys"], {"key": "semantics"}, {"key": "decimal"}]},
        semantics_dialects=lambda: ["spark", "trino"],
        decimal_size=lambda dialect, type_string: (25, 6) if type_string == "decimal(25,6)" else None,
    )
    monkeypatch.setattr(source_semantics, "_binding", lambda binding=None: binding or engine)

    def plan(**extra):
        target = tmp_path / "ads.yml"
        state = OsiSemanticModelTargetState()
        state.select(
            {
                "semantic_model_name": "ads",
                "semantic_model_file": "ads.yml",
                "absolute_path": str(target),
                "artifact_sha256": "",
                **extra,
            },
            mode="planned",
        )
        filesystem = SemanticModelFilesystemTools(
            root_path=str(tmp_path),
            current_node="semantic_modeling",
            mutation_guard=state.require_planned_path,
            mutation_callback=state.record_planned_write,
            osi_target_state=state,
        )
        return SemanticModelEditingTools(filesystem.workspace), target

    return plan


_ADS = {
    "name": "ads",
    "source": "analytics.ads",
    "fields": [
        {"name": "spend", "expression": {"sql": "spend"}},
        {"name": "clicks", "expression": {"sql": "clicks"}},
        {"name": "double_spend", "expression": {"sql": "spend * 2"}},
    ],
}


def test_new_model_planned_from_existing_sql_declares_its_source(planned_editor, monkeypatch):
    editor, target = planned_editor(source_semantics="spark")
    # The installed engine may predate the key it is told to require.
    monkeypatch.setattr(editor.workspace, "validate_document", lambda document: None)

    result = editor.upsert_osi_datasets("ads.yml", [_ADS])

    assert result.success == 1, result.error
    document = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert document["nonportable_extensions"] == [
        {
            "vendor_name": "DATUS",
            "data": {"v": datus_extension_version(), "semantics": "spark", "requires": ["semantics"]},
        }
    ]


def test_new_model_from_scratch_has_no_root_extension(planned_editor):
    editor, target = planned_editor()

    assert editor.upsert_osi_datasets("ads.yml", [_ADS]).success == 1

    assert "nonportable_extensions" not in yaml.safe_load(target.read_text(encoding="utf-8"))


def test_dataset_upsert_records_live_decimal_sizes(planned_editor):
    editor, target = planned_editor()
    looked_up = []

    def column_types(source):
        looked_up.append(source)
        return {"spend": "decimal(25,6)", "clicks": "bigint"}

    editor.workspace.column_types = column_types
    editor.workspace.column_type_dialect = "spark"

    result = editor.upsert_osi_datasets("ads.yml", [_ADS])

    assert result.success == 1, result.error
    assert result.result["decimal_sizes_from_live_schema"] == {"ads": ["spend"]}
    assert looked_up == ["analytics.ads"]
    fields = {
        field["name"]: field for field in yaml.safe_load(target.read_text(encoding="utf-8"))["datasets"][0]["fields"]
    }
    assert fields["spend"]["nonportable_extensions"] == [
        {"vendor_name": "DATUS", "data": {"v": datus_extension_version(), "decimal": {"precision": 25, "scale": 6}}}
    ]
    assert "nonportable_extensions" not in fields["clicks"]
    assert "nonportable_extensions" not in fields["double_spend"]

    # Resending the dataset without the size keeps the file as it is.
    again = editor.upsert_osi_datasets("ads.yml", [_ADS])
    assert again.success == 1, again.error
    assert again.result["unchanged"] == ["ads"]
    assert "decimal_sizes_from_live_schema" in again.result


def test_dataset_upsert_without_a_live_schema_writes_no_sizes(planned_editor):
    editor, target = planned_editor()

    def unreadable(source):
        raise RuntimeError("warehouse unavailable")

    editor.workspace.column_types = unreadable
    editor.workspace.column_type_dialect = "spark"

    result = editor.upsert_osi_datasets("ads.yml", [_ADS])

    assert result.success == 1, result.error
    assert "decimal_sizes_from_live_schema" not in result.result
    fields = yaml.safe_load(target.read_text(encoding="utf-8"))["datasets"][0]["fields"]
    assert all("nonportable_extensions" not in field for field in fields)


def test_installed_engine_accepts_declared_source_semantics(tmp_path):
    """With an engine that implements the keys, the declared model validates as written."""
    from datus.tools.func_tool.osi_target_tools import OsiSemanticModelTargetState
    from datus.tools.semantic_tools.dosi import source_semantics

    if not (source_semantics.supports_source_semantics() and source_semantics.supports_decimal_sizes()):
        pytest.skip("requires a dosi-engine wheel with DATUS semantics and decimal")
    declared = source_semantics.resolve_source_semantics("spark")
    assert declared == "spark"
    assert source_semantics.decimal_size("spark", "decimal(25,6)") == (25, 6)
    target = tmp_path / "ads.yml"
    state = OsiSemanticModelTargetState()
    state.select(
        {
            "semantic_model_name": "ads",
            "semantic_model_file": "ads.yml",
            "absolute_path": str(target),
            "artifact_sha256": "",
            "source_semantics": declared,
        },
        mode="planned",
    )
    filesystem = SemanticModelFilesystemTools(
        root_path=str(tmp_path),
        current_node="semantic_modeling",
        mutation_guard=state.require_planned_path,
        mutation_callback=state.record_planned_write,
        osi_target_state=state,
    )
    editor = SemanticModelEditingTools(filesystem.workspace)
    editor.workspace.column_types = lambda source: {"spend": "decimal(25,6)", "clicks": "bigint"}
    editor.workspace.column_type_dialect = "spark"

    result = editor.upsert_osi_datasets("ads.yml", [_ADS])

    assert result.success == 1, result.error
    assert result.result["decimal_sizes_from_live_schema"] == {"ads": ["spend"]}
    document = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert source_semantics.model_semantics(document) == "spark"
