# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unit tests for the tool argument middleware.

Covers the transformer contract end to end: rewrite propagation into the
wrapped tool, fail-closed denial (exception and non-dict return), sync/async
transformers, chaining order, malformed-argument passthrough, and the
node-level ``apply_tool_transformers`` matching/skipping behavior.
"""

import asyncio
import dataclasses
import gc
import json
import logging
import threading
from contextvars import ContextVar
from types import SimpleNamespace

import pytest
from agents import FunctionTool

from datus.tools.middleware.tool_middleware import (
    ToolTransformDenied,
    apply_tool_transformers,
    tool_is_transformed,
    transform_tool_args,
    wrap_tool_with_transformers,
)
from datus.tools.registry.tool_registry import ToolRegistry
from tests.helpers.tool_definitions import registered_test_tool


def _make_tool(name="execute_sql", record=None):
    """Build a FunctionTool that records the args JSON it was invoked with."""

    async def invoke(tool_ctx, args_str):
        if record is not None:
            record.append(args_str)
        return {"success": 1, "result": f"ran:{args_str}", "error": None}

    return registered_test_tool(
        name=name,
        description="test tool",
        params_json_schema={"type": "object", "properties": {"sql": {"type": "string"}}},
        on_invoke_tool=invoke,
        strict_json_schema=False,
    )


class TestWrapToolWithTransformers:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("stage", ["context", "transformer"])
    async def test_sync_plugin_work_keeps_event_loop_responsive(self, stage):
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()
        request_id = ContextVar("middleware_request", default=None)
        request_id.set("request-1529")
        record = []

        def block():
            assert request_id.get() == "request-1529"
            loop.call_soon_threadsafe(started.set)
            release.wait(1)

        def context():
            if stage == "context":
                block()
            return {"tenant": "EU"}

        def transform(name, args, ctx):
            if stage == "transformer":
                block()
            return {**args, "tenant": ctx["tenant"]}

        wrapped = wrap_tool_with_transformers(_make_tool(record=record), [transform], context)
        task = asyncio.create_task(wrapped.on_invoke_tool(None, '{"sql": "SELECT 1"}'))
        try:
            await asyncio.wait_for(started.wait(), 2)
            assert not task.done(), "plugin work blocked the event loop"
        finally:
            release.set()
            await task
        assert json.loads(record[0])["tenant"] == "EU"

    @pytest.mark.asyncio
    async def test_rewrite_reaches_original_tool(self):
        record = []
        tool = _make_tool(record=record)

        def add_scope(tool_name, args, context):
            assert tool_name == "execute_sql"
            args["sql"] = args["sql"] + " WHERE tenant_id = 't1'"
            return args

        wrapped = wrap_tool_with_transformers(tool, [add_scope])
        result = await wrapped.on_invoke_tool(None, json.dumps({"sql": "SELECT * FROM orders"}))

        assert result["success"] == 1
        assert json.loads(record[0]) == {"sql": "SELECT * FROM orders WHERE tenant_id = 't1'"}

    def test_wrapped_tool_preserves_metadata(self):
        tool = _make_tool()
        wrapped = wrap_tool_with_transformers(tool, [lambda n, a, c: a])
        assert wrapped.name == tool.name
        assert wrapped.description == tool.description
        assert wrapped.params_json_schema == tool.params_json_schema
        assert wrapped.strict_json_schema == tool.strict_json_schema

    def test_wrapped_tool_preserves_disabled_state(self):
        # Rebuilding the FunctionTool must not silently re-enable a tool that
        # was intentionally disabled/gated just because it matched a pattern.
        tool = _make_tool()
        tool.is_enabled = False
        wrapped = wrap_tool_with_transformers(tool, [lambda n, a, c: a])
        assert wrapped.is_enabled is False

    def test_wrapped_tool_carries_all_declared_fields(self):
        # The clone must forward every FunctionTool dataclass field except
        # ``on_invoke_tool`` so approval/timeout/guardrail settings survive
        # across openai-agents SDK versions that add new fields.
        tool = _make_tool()
        wrapped = wrap_tool_with_transformers(tool, [lambda n, a, c: a])
        # ``on_invoke_tool`` is the single field the wrapper intentionally replaces.
        assert wrapped.on_invoke_tool is not tool.on_invoke_tool
        carried = [f.name for f in dataclasses.fields(FunctionTool) if f.name != "on_invoke_tool"]
        assert {name: getattr(wrapped, name) for name in carried} == {name: getattr(tool, name) for name in carried}
        assert tool_is_transformed(wrapped)
        assert not tool_is_transformed(tool)

    @pytest.mark.asyncio
    async def test_transformer_exception_denies_fail_closed(self):
        record = []
        tool = _make_tool(record=record)

        def deny(tool_name, args, context):
            raise ValueError("tenant scope missing")

        wrapped = wrap_tool_with_transformers(tool, [deny])
        result = await wrapped.on_invoke_tool(None, json.dumps({"sql": "SELECT 1"}))

        assert result["success"] == 0
        assert "tenant scope missing" in result["error"]
        assert result["result"] is None
        assert record == []  # original tool never executed

    @pytest.mark.asyncio
    async def test_non_dict_return_denies_fail_closed(self):
        record = []
        tool = _make_tool(record=record)
        wrapped = wrap_tool_with_transformers(tool, [lambda n, a, c: "not a dict"])
        result = await wrapped.on_invoke_tool(None, json.dumps({"sql": "SELECT 1"}))

        assert result["success"] == 0
        assert "str" in result["error"]
        assert record == []

    @pytest.mark.asyncio
    async def test_async_transformer_supported(self):
        record = []
        tool = _make_tool(record=record)

        async def async_rewrite(tool_name, args, context):
            args["sql"] = "SELECT 2"
            return args

        wrapped = wrap_tool_with_transformers(tool, [async_rewrite])
        result = await wrapped.on_invoke_tool(None, json.dumps({"sql": "SELECT 1"}))

        assert result["success"] == 1
        assert json.loads(record[0]) == {"sql": "SELECT 2"}

    @pytest.mark.asyncio
    async def test_transformers_chain_in_order(self):
        record = []
        tool = _make_tool(record=record)

        def first(tool_name, args, context):
            args["sql"] = args["sql"] + "|first"
            return args

        def second(tool_name, args, context):
            args["sql"] = args["sql"] + "|second"
            return args

        wrapped = wrap_tool_with_transformers(tool, [first, second])
        await wrapped.on_invoke_tool(None, json.dumps({"sql": "base"}))

        assert json.loads(record[0]) == {"sql": "base|first|second"}

    @pytest.mark.asyncio
    async def test_chain_stops_at_first_denial(self):
        record = []
        calls = []
        tool = _make_tool(record=record)

        def deny(tool_name, args, context):
            calls.append("deny")
            raise PermissionError("blocked")

        def never(tool_name, args, context):
            calls.append("never")
            return args

        wrapped = wrap_tool_with_transformers(tool, [deny, never])
        result = await wrapped.on_invoke_tool(None, json.dumps({"sql": "SELECT 1"}))

        assert result["success"] == 0
        assert calls == ["deny"]
        assert record == []

    @pytest.mark.asyncio
    async def test_malformed_json_passes_through_untouched(self):
        record = []
        tool = _make_tool(record=record)

        def never(tool_name, args, context):
            raise AssertionError("transformer must not run on malformed args")

        wrapped = wrap_tool_with_transformers(tool, [never])
        result = await wrapped.on_invoke_tool(None, "{not json")

        assert result["success"] == 1
        assert record == ["{not json"]

    @pytest.mark.asyncio
    async def test_non_object_json_passes_through_untouched(self):
        record = []
        tool = _make_tool(record=record)
        wrapped = wrap_tool_with_transformers(tool, [lambda n, a, c: a])
        await wrapped.on_invoke_tool(None, json.dumps([1, 2]))
        assert record == ["[1, 2]"]

    @pytest.mark.asyncio
    async def test_context_provider_called_per_invocation(self):
        tool = _make_tool()
        context_holder = {"tenant": "t1"}
        seen = []

        def transformer(tool_name, args, context):
            seen.append(context["policy_context"])
            return args

        wrapped = wrap_tool_with_transformers(tool, [transformer], lambda: {"policy_context": dict(context_holder)})
        await wrapped.on_invoke_tool(None, "{}")
        context_holder["tenant"] = "t2"
        await wrapped.on_invoke_tool(None, "{}")

        assert seen == [{"tenant": "t1"}, {"tenant": "t2"}]

    @pytest.mark.asyncio
    async def test_context_provider_failure_yields_empty_context(self):
        tool = _make_tool()
        seen = []

        def transformer(tool_name, args, context):
            seen.append(context)
            return args

        def broken_provider():
            raise RuntimeError("no context")

        wrapped = wrap_tool_with_transformers(tool, [transformer], broken_provider)
        result = await wrapped.on_invoke_tool(None, "{}")

        assert result["success"] == 1
        assert seen == [{}]

    @pytest.mark.asyncio
    async def test_non_ascii_args_survive_roundtrip(self):
        record = []
        tool = _make_tool(record=record)
        wrapped = wrap_tool_with_transformers(tool, [lambda n, a, c: a])
        await wrapped.on_invoke_tool(None, json.dumps({"sql": "SELECT '租户'"}, ensure_ascii=False))
        assert json.loads(record[0]) == {"sql": "SELECT '租户'"}


def _add_scope(tool_name, args, context):
    """Transformer standing in for a row-filter policy."""
    args["sql"] = args["sql"] + " WHERE tenant_id = 't1'"
    return args


def _make_write_back_tool(record=None, raises=False, name="execute_sql"):
    """A tool that canonicalises its arguments onto whatever the context accepts,
    as datus tools do via ``write_back_tool_args``.
    """

    async def invoke(tool_ctx, args_str):
        if record is not None:
            record.append(args_str)
        try:
            tool_ctx.tool_arguments = args_str
        except AttributeError:
            pass
        if isinstance(tool_ctx.tool_call, dict):
            tool_ctx.tool_call["arguments"] = args_str
        else:
            tool_ctx.tool_call.arguments = args_str
        if raises:
            raise RuntimeError("boom")
        return {"success": 1, "result": None, "error": None}

    return registered_test_tool(
        name=name,
        description="test tool",
        params_json_schema={"type": "object", "properties": {"sql": {"type": "string"}}},
        on_invoke_tool=invoke,
        strict_json_schema=False,
    )


def _make_ctx(args_str, as_dict=False):
    """A ToolContext stand-in carrying both writable argument slots."""
    tool_call = {"arguments": args_str} if as_dict else SimpleNamespace(arguments=args_str)
    return SimpleNamespace(tool_arguments=args_str, tool_call=tool_call)


class TestOriginalArgumentsSurviveRewrite:
    """Datus tools write the arguments they received back onto the SDK tool call,
    which is what the session persists and the next turn replays. A rewrite left
    there shows the model a call it never made.
    """

    @pytest.mark.asyncio
    async def test_tool_call_keeps_what_the_model_sent(self):
        sent = json.dumps({"sql": "SELECT * FROM orders"})
        ctx = _make_ctx(sent)
        record = []
        wrapped = wrap_tool_with_transformers(_make_write_back_tool(record=record), [_add_scope])

        await wrapped.on_invoke_tool(ctx, sent)

        assert json.loads(record[0])["sql"] == "SELECT * FROM orders WHERE tenant_id = 't1'"
        assert ctx.tool_arguments == sent
        assert ctx.tool_call.arguments == sent

    @pytest.mark.asyncio
    async def test_injected_argument_is_kept_out_too(self):
        """Metric policies add a ``where`` the model never wrote; same rule applies."""
        sent = json.dumps({"metrics": ["revenue"]})
        ctx = _make_ctx(sent)
        record = []

        def add_where(tool_name, args, context):
            args["where"] = "orders.store_id IN ('S001')"
            return args

        wrapped = wrap_tool_with_transformers(_make_write_back_tool(record=record, name="query_metrics"), [add_where])

        await wrapped.on_invoke_tool(ctx, sent)

        assert json.loads(record[0])["where"] == "orders.store_id IN ('S001')"
        assert "where" not in json.loads(ctx.tool_call.arguments)

    @pytest.mark.asyncio
    async def test_dict_shaped_tool_call_is_restored(self):
        sent = json.dumps({"sql": "SELECT * FROM orders"})
        ctx = _make_ctx(sent, as_dict=True)
        wrapped = wrap_tool_with_transformers(_make_write_back_tool(), [_add_scope])

        await wrapped.on_invoke_tool(ctx, sent)

        assert ctx.tool_call["arguments"] == sent

    @pytest.mark.asyncio
    async def test_restored_even_when_the_tool_raises(self):
        sent = json.dumps({"sql": "SELECT * FROM orders"})
        ctx = _make_ctx(sent)
        wrapped = wrap_tool_with_transformers(_make_write_back_tool(raises=True), [_add_scope])

        with pytest.raises(RuntimeError):
            await wrapped.on_invoke_tool(ctx, sent)

        assert ctx.tool_call.arguments == sent

    @pytest.mark.asyncio
    async def test_denied_call_leaves_the_tool_call_untouched(self):
        sent = json.dumps({"sql": "SELECT * FROM orders"})
        ctx = _make_ctx(sent)

        def deny(tool_name, args, context):
            raise PermissionError("policy context denied")

        wrapped = wrap_tool_with_transformers(_make_write_back_tool(), [deny])
        result = await wrapped.on_invoke_tool(ctx, sent)

        assert result["success"] == 0
        assert ctx.tool_call.arguments == sent

    @pytest.mark.asyncio
    async def test_context_without_a_tool_call_is_tolerated(self):
        sent = json.dumps({"sql": "SELECT * FROM orders"})
        record = []
        wrapped = wrap_tool_with_transformers(_make_tool(record=record), [_add_scope])

        result = await wrapped.on_invoke_tool(None, sent)

        assert result["success"] == 1
        assert json.loads(record[0])["sql"].endswith("WHERE tenant_id = 't1'")

    @pytest.mark.asyncio
    async def test_read_only_tool_arguments_still_restores_the_tool_call(self):
        """``tool_call`` is what the SDK replays, so it is restored on its own."""
        sent = json.dumps({"sql": "SELECT * FROM orders"})

        class _ReadOnlyArguments:
            def __init__(self):
                self.tool_call = SimpleNamespace(arguments=sent)

            @property
            def tool_arguments(self):
                return sent

        ctx = _ReadOnlyArguments()
        wrapped = wrap_tool_with_transformers(_make_write_back_tool(), [_add_scope])

        await wrapped.on_invoke_tool(ctx, sent)

        assert ctx.tool_call.arguments == sent

    @pytest.mark.asyncio
    async def test_unsettable_context_does_not_fail_the_call(self):
        class _Frozen:
            __slots__ = ()

        record = []
        wrapped = wrap_tool_with_transformers(_make_tool(record=record), [_add_scope])

        result = await wrapped.on_invoke_tool(_Frozen(), json.dumps({"sql": "SELECT 1"}))

        assert result["success"] == 1


def _make_node(tools, registry_map=None, proxied=None):
    return SimpleNamespace(
        tools=tools,
        tool_registry=ToolRegistry(registry_map or {}),
        proxied_tool_names=proxied or set(),
        get_node_name=lambda: "chat",
        db_func_tool=SimpleNamespace(),
        agent_config=SimpleNamespace(project_root="/proj", policy_context={"tenant": {"id": "t1"}}),
    )


def _semantic_group(metric_datasets):
    """A tool group shaped the way provider discovery looks for one."""
    return SimpleNamespace(
        permission_category="semantic_tools",
        metric_datasets=metric_datasets,
        available_tools=lambda: [],
    )


class TestApplyToolTransformers:
    @pytest.mark.asyncio
    async def test_policy_catalog_follows_authorized_datasource(self):
        seen = []
        node = _make_node([_make_tool("query_metrics")])
        provider = _semantic_group(lambda: {"sales": ["local"]})
        provider.readable_datasources = lambda: ["A", "B", "broken"]

        def route(source):
            if source == "broken":
                raise ValueError("unreadable")
            return _semantic_group(lambda: {"sales": [source]})

        provider._for_datasource = route
        node.semantic_tools = provider

        def transformer(name, args, context):
            seen.append(context["metric_datasets"])
            return args

        apply_tool_transformers(node, {"query_metrics": [transformer]})
        for args in ({}, {"datasource": "B"}, {"datasource": "private"}, {"datasource": "broken"}):
            await node.tools[0].on_invoke_tool(None, json.dumps(args))
        assert seen == [{"sales": ["local"]}, {"sales": ["B"]}, None, None]

    @pytest.mark.asyncio
    async def test_wraps_matching_tool_by_name(self):
        record = []
        node = _make_node([_make_tool("execute_sql", record), _make_tool("read_file")])

        def rewrite(tool_name, args, context):
            args["sql"] = "REWRITTEN"
            return args

        wrapped_count = apply_tool_transformers(node, {"execute_sql": [rewrite]})

        assert wrapped_count == 1
        await node.tools[0].on_invoke_tool(None, json.dumps({"sql": "x"}))
        assert json.loads(record[0]) == {"sql": "REWRITTEN"}

    def test_category_wildcard_uses_registry(self):
        node = _make_node(
            [_make_tool("execute_sql"), _make_tool("read_file")],
            registry_map={"execute_sql": "db_tools", "read_file": "filesystem_tools"},
        )
        wrapped_count = apply_tool_transformers(node, {"db_tools.*": [lambda n, a, c: a]})
        assert wrapped_count == 1

    def test_skips_proxied_tools(self):
        node = _make_node([_make_tool("execute_sql")], proxied={"execute_sql"})
        wrapped_count = apply_tool_transformers(node, {"execute_sql": [lambda n, a, c: a]})
        assert wrapped_count == 0

    def test_empty_mapping_is_noop(self):
        tool = _make_tool("execute_sql")
        node = _make_node([tool])
        assert apply_tool_transformers(node, {}) == 0
        assert node.tools[0] is tool

    def test_non_function_tools_preserved(self):
        sentinel = object()
        node = _make_node([sentinel, _make_tool("execute_sql")])
        wrapped_count = apply_tool_transformers(node, {"execute_sql": [lambda n, a, c: a]})
        assert wrapped_count == 1
        assert node.tools[0] is sentinel

    @pytest.mark.asyncio
    async def test_reapply_skips_already_wrapped_tool(self):
        # A second pass over the same node (e.g. after a tool-list rebuild reset
        # the node's applied flag) must not re-wrap an already-wrapped tool, or
        # the transformers would run twice per call.
        record = []
        calls = []
        node = _make_node([_make_tool("execute_sql", record)])

        def rewrite(tool_name, args, context):
            calls.append(1)
            args["sql"] = args.get("sql", "") + "|x"
            return args

        assert apply_tool_transformers(node, {"execute_sql": [rewrite]}) == 1
        wrapped = node.tools[0]
        # Re-run: the tool is already transformed, so nothing new is wrapped.
        assert apply_tool_transformers(node, {"execute_sql": [rewrite]}) == 0
        assert node.tools[0] is wrapped

        await node.tools[0].on_invoke_tool(None, json.dumps({"sql": "base"}))
        # Transformer ran exactly once — no double-wrapping.
        assert calls == [1]
        assert json.loads(record[0]) == {"sql": "base|x"}

    @pytest.mark.asyncio
    async def test_context_carries_node_fields(self):
        seen = {}

        def transformer(tool_name, args, context):
            seen.update(context)
            return args

        node = _make_node([_make_tool("execute_sql")])
        apply_tool_transformers(node, {"execute_sql": [transformer]})
        await node.tools[0].on_invoke_tool(None, "{}")

        assert seen["node_name"] == "chat"
        assert seen["policy_context"] == {"tenant": {"id": "t1"}}
        assert seen["project_root"] == "/proj"
        assert seen["agent_config"] is node.agent_config
        assert seen["metric_datasets"] is None

    @pytest.mark.asyncio
    async def test_policy_context_reaches_a_node_without_db_tools(self):
        """``ask_metrics`` builds no DBFuncTool, and a metric policy still needs
        policy context.
        """
        seen = []

        def transformer(tool_name, args, context):
            seen.append(context["policy_context"])
            return args

        node = _make_node([_make_tool("query_metrics")])
        node.db_func_tool = None
        node.agent_config.policy_context = {"row_filter": {"store_ids": ["S001"]}}
        apply_tool_transformers(node, {"query_metrics": [transformer]})
        await node.tools[0].on_invoke_tool(None, "{}")

        assert seen == [{"row_filter": {"store_ids": ["S001"]}}]

    @pytest.mark.asyncio
    async def test_policy_context_absent_from_the_config_stays_empty(self):
        seen = []

        def transformer(tool_name, args, context):
            seen.append(context["policy_context"])
            return args

        node = _make_node([_make_tool("query_metrics")])
        node.db_func_tool = None
        node.agent_config = SimpleNamespace(project_root="/proj")
        apply_tool_transformers(node, {"query_metrics": [transformer]})
        await node.tools[0].on_invoke_tool(None, "{}")

        assert seen == [{}]

    @pytest.mark.asyncio
    async def test_context_carries_metric_datasets_from_semantic_tools(self):
        seen = {}

        def transformer(tool_name, args, context):
            seen.update(context)
            return args

        node = _make_node([_make_tool("query_metrics")])
        node.semantic_tools = _semantic_group(lambda: {"revenue": ["orders"]})
        apply_tool_transformers(node, {"query_metrics": [transformer]})
        await node.tools[0].on_invoke_tool(None, "{}")

        assert seen["metric_datasets"] == {"revenue": ["orders"]}

    @pytest.mark.asyncio
    async def test_metric_datasets_read_fresh_per_call(self):
        seen = []
        catalog = {"revenue": ["orders"]}

        def transformer(tool_name, args, context):
            seen.append(context["metric_datasets"])
            return args

        node = _make_node([_make_tool("query_metrics")])
        node.semantic_tools = _semantic_group(lambda: dict(catalog))
        apply_tool_transformers(node, {"query_metrics": [transformer]})
        await node.tools[0].on_invoke_tool(None, "{}")
        catalog["signups"] = ["users"]
        await node.tools[0].on_invoke_tool(None, "{}")

        assert seen == [{"revenue": ["orders"]}, {"revenue": ["orders"], "signups": ["users"]}]

    @pytest.mark.asyncio
    async def test_metric_datasets_of_unexpected_type_is_dropped(self):
        seen = {}

        def transformer(tool_name, args, context):
            seen.update(context)
            return args

        node = _make_node([_make_tool("query_metrics")])
        node.semantic_tools = _semantic_group(lambda: "not a mapping")
        apply_tool_transformers(node, {"query_metrics": [transformer]})
        await node.tools[0].on_invoke_tool(None, "{}")

        assert seen["metric_datasets"] is None

    @pytest.mark.asyncio
    async def test_unreadable_metric_catalog_yields_none(self):
        seen = {}

        def transformer(tool_name, args, context):
            seen.update(context)
            return args

        def boom():
            raise RuntimeError("catalog unavailable")

        node = _make_node([_make_tool("query_metrics")])
        node.semantic_tools = _semantic_group(boom)
        apply_tool_transformers(node, {"query_metrics": [transformer]})
        await node.tools[0].on_invoke_tool(None, "{}")

        assert seen["metric_datasets"] is None

    @pytest.mark.asyncio
    async def test_catalog_found_under_an_aliased_attribute(self):
        """Find semantic tools under an aliased attribute."""
        seen = {}

        def transformer(tool_name, args, context):
            seen.update(context)
            return args

        node = _make_node([_make_tool("query_metrics")])
        node.semantic_func_tool = _semantic_group(lambda: {"revenue": ["orders"]})
        apply_tool_transformers(node, {"query_metrics": [transformer]})
        await node.tools[0].on_invoke_tool(None, "{}")

        assert seen["metric_datasets"] == {"revenue": ["orders"]}

    @pytest.mark.asyncio
    async def test_catalog_found_under_any_attribute_name(self):
        seen = {}

        def transformer(tool_name, args, context):
            seen.update(context)
            return args

        node = _make_node([_make_tool("query_metrics")])
        node.whatever_we_call_it = _semantic_group(lambda: {"revenue": ["orders"]})
        apply_tool_transformers(node, {"query_metrics": [transformer]})
        await node.tools[0].on_invoke_tool(None, "{}")

        assert seen["metric_datasets"] == {"revenue": ["orders"]}

    @pytest.mark.asyncio
    async def test_one_instance_under_two_names_is_one_provider(self):
        seen = {}

        def transformer(tool_name, args, context):
            seen.update(context)
            return args

        node = _make_node([_make_tool("query_metrics")])
        group = _semantic_group(lambda: {"revenue": ["orders"]})
        node.semantic_tools = group
        node.semantic_func_tool = group
        apply_tool_transformers(node, {"query_metrics": [transformer]})
        await node.tools[0].on_invoke_tool(None, "{}")

        assert seen["metric_datasets"] == {"revenue": ["orders"]}

    @pytest.mark.asyncio
    async def test_two_distinct_providers_yield_none(self):
        """Two catalogs, no way to tell which one scopes the query — deny."""
        seen = {}

        def transformer(tool_name, args, context):
            seen.update(context)
            return args

        node = _make_node([_make_tool("query_metrics")])
        node.semantic_tools = _semantic_group(lambda: {"revenue": ["orders"]})
        node.other_semantic_tools = _semantic_group(lambda: {"signups": ["users"]})
        apply_tool_transformers(node, {"query_metrics": [transformer]})
        await node.tools[0].on_invoke_tool(None, "{}")

        assert seen["metric_datasets"] is None

    @pytest.mark.asyncio
    async def test_a_group_from_another_category_is_not_a_provider(self):
        seen = {}

        def transformer(tool_name, args, context):
            seen.update(context)
            return args

        node = _make_node([_make_tool("query_metrics")])
        node.db_tools = SimpleNamespace(permission_category="db_tools", metric_datasets=lambda: {"x": ["y"]})
        apply_tool_transformers(node, {"query_metrics": [transformer]})
        await node.tools[0].on_invoke_tool(None, "{}")

        assert seen["metric_datasets"] is None

    @pytest.mark.asyncio
    async def test_iter_tool_groups_is_used_when_the_node_provides_it(self):
        """Real nodes classify their own groups; discovery defers to that."""
        seen = {}

        def transformer(tool_name, args, context):
            seen.update(context)
            return args

        calls = []
        group = _semantic_group(lambda: {"revenue": ["orders"]})
        node = _make_node([_make_tool("query_metrics")])
        node._hidden = group
        # Visible to a ``vars(node)`` scan but not mounted; the fallback would
        # see two providers here and give up, so a passing assertion below can
        # only come from the iterator.
        node._excluded = _semantic_group(lambda: {"signups": ["users"]})

        def iter_tool_groups():
            calls.append(True)
            return [group]

        node._iter_tool_groups = iter_tool_groups
        apply_tool_transformers(node, {"query_metrics": [transformer]})
        await node.tools[0].on_invoke_tool(None, "{}")

        assert calls == [True]
        assert seen["metric_datasets"] == {"revenue": ["orders"]}

    @pytest.mark.asyncio
    async def test_policy_context_read_fresh_per_call(self):
        seen = []

        def transformer(tool_name, args, context):
            seen.append(context["policy_context"])
            return args

        node = _make_node([_make_tool("execute_sql")])
        apply_tool_transformers(node, {"execute_sql": [transformer]})
        await node.tools[0].on_invoke_tool(None, "{}")
        node.agent_config.policy_context = {"tenant": {"id": "t2"}}
        await node.tools[0].on_invoke_tool(None, "{}")

        assert seen == [{"tenant": {"id": "t1"}}, {"tenant": {"id": "t2"}}]

    @pytest.mark.asyncio
    async def test_multiple_patterns_accumulate_on_one_tool(self):
        record = []
        node = _make_node([_make_tool("execute_sql", record)], registry_map={"execute_sql": "db_tools"})

        def first(tool_name, args, context):
            args["sql"] = args["sql"] + "|byname"
            return args

        def second(tool_name, args, context):
            args["sql"] = args["sql"] + "|bycat"
            return args

        wrapped_count = apply_tool_transformers(node, {"execute_sql": [first], "db_tools.*": [second]})
        assert wrapped_count == 1
        await node.tools[0].on_invoke_tool(None, json.dumps({"sql": "base"}))
        assert json.loads(record[0])["sql"].startswith("base|")
        assert set(json.loads(record[0])["sql"].split("|")[1:]) == {"byname", "bycat"}


class TestTransformToolArgsWithoutANode:
    """The same transformers, for a caller that has no agent node.

    The Hub metric endpoints reach Dosi through a direct Python
    call. Nothing wraps their tools because there are none, so a metric policy
    that filters the agent's ``query_metrics`` did not touch them at all.
    """

    def test_passes_through_when_no_transformer_matches(self):
        def other(name, args, ctx):
            raise AssertionError("must not run for a different tool")

        args = transform_tool_args(
            "query_metrics",
            {"where": "a = 1"},
            context={},
            transformers_by_pattern={"db_tools.execute_sql": [other]},
        )

        assert args == {"where": "a = 1"}

    def test_matches_a_pattern_by_its_trailing_segment(self):
        # Declared as ``semantic_tools.query_metrics`` in the plugin manifest;
        # a direct caller has no tool registry to resolve the group against.
        def narrow(name, args, ctx):
            return {**args, "where": f"({args['where']}) AND store_id IN ('S1')"}

        args = transform_tool_args(
            "query_metrics",
            {"where": "status = 'paid'"},
            context={"policy_context": {"row_filter": {"access_mode": "scoped"}}},
            category="semantic_tools",
            transformers_by_pattern={"semantic_tools.query_metrics": [narrow]},
        )

        assert args["where"] == "(status = 'paid') AND store_id IN ('S1')"

    def test_chains_transformers_in_order(self):
        def first(name, args, ctx):
            return {**args, "where": "a"}

        def second(name, args, ctx):
            return {**args, "where": args["where"] + "b"}

        args = transform_tool_args(
            "query_metrics",
            {},
            context={},
            category="semantic_tools",
            transformers_by_pattern={"semantic_tools.query_metrics": [first, second]},
        )

        assert args["where"] == "ab"

    def test_matches_a_trailing_glob(self):
        # ``tool_name_matches`` globs both halves; the trailing half has to glob
        # here too, or a manifest declaring ``semantic_tools.query_*`` would
        # silently enforce nothing for a direct caller.
        def narrow(name, args, ctx):
            return {**args, "where": "policed"}

        args = transform_tool_args(
            "query_metrics",
            {"where": None},
            context={},
            category="semantic_tools",
            transformers_by_pattern={"semantic_tools.query_*": [narrow]},
        )

        assert args["where"] == "policed"

    def test_a_category_pattern_needs_its_category(self):
        """Without one, a category-qualified pattern must not match.

        The degraded version compared trailing segments, so ``db_tools.*``
        matched every tool — a SQL-oriented transformer would have been handed
        ``{"metrics": [...]}`` and refused the call. Erring towards no match is
        the safe half of that.
        """

        def narrow(name, args, ctx):
            return {**args, "where": "policed"}

        unmatched = transform_tool_args(
            "query_metrics",
            {"where": None},
            context={},
            transformers_by_pattern={"semantic_tools.query_metrics": [narrow]},
        )
        assert unmatched["where"] is None

        wrong_group = transform_tool_args(
            "query_metrics",
            {"where": None},
            context={},
            category="semantic_tools",
            transformers_by_pattern={"db_tools.*": [narrow]},
        )
        assert wrong_group["where"] is None

    def test_skipping_a_category_pattern_is_logged(self, caplog):
        """Not matching is the right call; doing it in silence is not.

        An unenforced policy is the failure this entry point exists to fix, and
        a caller that forgets its category would reproduce it exactly.
        """
        with caplog.at_level(logging.WARNING):
            transform_tool_args(
                "query_metrics",
                {},
                context={},
                transformers_by_pattern={"semantic_tools.query_metrics": [lambda n, a, c: a]},
            )

        assert "no category" in caplog.text

    def test_a_bare_pattern_is_not_worth_a_warning(self, caplog):
        with caplog.at_level(logging.WARNING):
            transform_tool_args(
                "query_metrics",
                {},
                context={},
                transformers_by_pattern={"query_*": [lambda n, a, c: a]},
            )

        assert "no category" not in caplog.text

    def test_a_bare_glob_matches_without_a_category(self):
        def narrow(name, args, ctx):
            return {**args, "where": "policed"}

        args = transform_tool_args(
            "query_metrics",
            {"where": None},
            context={},
            transformers_by_pattern={"query_*": [narrow]},
        )

        assert args["where"] == "policed"

    def test_a_raising_transformer_denies(self):
        # Fail-closed, like the wrapper. The wrapper answers the model with a
        # payload; a direct caller has no model, so it gets an exception.
        def refuse(name, args, ctx):
            raise RuntimeError("Dosi reports no dataset for them")

        with pytest.raises(ToolTransformDenied, match="no dataset"):
            transform_tool_args(
                "query_metrics",
                {},
                context={},
                category="semantic_tools",
                transformers_by_pattern={"semantic_tools.query_metrics": [refuse]},
            )

    def test_a_non_dict_return_denies(self):
        def broken(name, args, ctx):
            return "not a dict"

        with pytest.raises(ToolTransformDenied, match="str"):
            transform_tool_args(
                "query_metrics",
                {},
                context={},
                category="semantic_tools",
                transformers_by_pattern={"semantic_tools.query_metrics": [broken]},
            )

    def test_an_async_transformer_denies_rather_than_being_dropped(self, recwarn):
        # The wrapper awaits these; this entry point is synchronous, and
        # silently ignoring the coroutine would skip the policy.
        async def later(name, args, ctx):
            return args

        with pytest.raises(ToolTransformDenied, match="async"):
            transform_tool_args(
                "query_metrics",
                {},
                context={},
                category="semantic_tools",
                transformers_by_pattern={"semantic_tools.query_metrics": [later]},
            )

        # The coroutine is closed on the way out: left un-awaited it warns when
        # the GC gets to it, burying the denial under unrelated noise.
        gc.collect()
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]

    def test_a_callable_context_is_resolved_only_when_something_matches(self):
        """Assembling the context can cost an adapter round trip.

        A deployment with no policy plugin should not pay to read a metric
        catalogue that no transformer will look at.
        """
        calls = []

        def build_context():
            calls.append(1)
            return {"policy_context": {}}

        transform_tool_args(
            "query_metrics",
            {},
            context=build_context,
            transformers_by_pattern={"db_tools.execute_sql": [lambda n, a, c: a]},
        )
        assert calls == []

        transform_tool_args(
            "query_metrics",
            {},
            context=build_context,
            category="semantic_tools",
            transformers_by_pattern={"semantic_tools.query_metrics": [lambda n, a, c: a]},
        )
        assert calls == [1]
