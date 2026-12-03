# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unit tests for proxy_tool module."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from datus.api.models.chat_models import ToolResultInput
from datus.api.routes.chat_routes import submit_tool_result
from datus.storage.semantic_model.turn_changes import SemanticModelTurnChanges
from datus.tools.func_tool.semantic_model_editing_tools import SemanticModelEditingTools
from datus.tools.proxy.proxy_tool import (
    _FS_DEPENDENT_NODES,
    _matches,
    _parse_patterns,
    apply_proxy_tools,
    create_proxy_tool,
)
from datus.tools.proxy.tool_result_channel import ToolResultChannel
from datus.tools.registry.tool_registry import ToolRegistry
from tests.helpers.tool_definitions import registered_test_tool

# ---------------------------------------------------------------------------
# Tests: _parse_patterns
# ---------------------------------------------------------------------------


@pytest.mark.ci
class TestParsePatterns:
    def test_category_dot_method(self):
        result = _parse_patterns(["filesystem_tools.*"])
        assert result == [("filesystem_tools", "*")]

    def test_bare_tool_name(self):
        result = _parse_patterns(["read_file"])
        assert result == [(None, "read_file")]

    def test_wildcard(self):
        result = _parse_patterns(["*"])
        assert result == [(None, "*")]

    def test_multiple_patterns(self):
        result = _parse_patterns(["db_tools.*", "read_file", "skills.load_*"])
        assert result == [
            ("db_tools", "*"),
            (None, "read_file"),
            ("skills", "load_*"),
        ]


# ---------------------------------------------------------------------------
# Tests: _matches
# ---------------------------------------------------------------------------


@pytest.mark.ci
class TestMatches:
    def test_category_wildcard_match(self):
        registry = {"read_file": "filesystem_tools"}
        patterns = [("filesystem_tools", "*")]
        assert _matches("read_file", registry, patterns) is True

    def test_category_wildcard_no_match(self):
        registry = {"read_file": "filesystem_tools"}
        patterns = [("db_tools", "*")]
        assert _matches("read_file", registry, patterns) is False

    def test_bare_name_match(self):
        registry = {}
        patterns = [(None, "read_file")]
        assert _matches("read_file", registry, patterns) is True

    def test_bare_glob_match(self):
        registry = {}
        patterns = [(None, "read_*")]
        assert _matches("read_file", registry, patterns) is True

    def test_bare_glob_no_match(self):
        registry = {}
        patterns = [(None, "write_*")]
        assert _matches("read_file", registry, patterns) is False

    def test_wildcard_matches_all(self):
        registry = {}
        patterns = [(None, "*")]
        assert _matches("anything", registry, patterns) is True

    def test_no_category_in_registry_for_category_pattern(self):
        registry = {}
        patterns = [("filesystem_tools", "*")]
        assert _matches("read_file", registry, patterns) is False


# ---------------------------------------------------------------------------
# Tests: create_proxy_tool
# ---------------------------------------------------------------------------


@pytest.mark.ci
class TestCreateProxyTool:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("matching_path", [True, False])
    async def test_successful_ide_receipt_is_only_recorded_for_the_requested_model(self, tmp_path, matching_path):
        channel = ToolResultChannel()
        original = registered_test_tool(
            name="write_file",
            description="Write file",
            params_json_schema={"type": "object", "properties": {}},
            on_invoke_tool=lambda ctx, args: {"success": 1},
        )
        proxy = create_proxy_tool(original, channel)
        tracker = SemanticModelTurnChanges(tmp_path)
        requested = "subject/semantic_models/shop/model.yaml"
        receipt = {
            "filePath": requested if matching_path else "subject/semantic_models/shop/another.yaml",
            "oldText": None,
            "newText": "# model\n",
        }
        node = SimpleNamespace(scope="user", tool_channel=channel)
        svc = SimpleNamespace(task_manager=SimpleNamespace(get_task=lambda _: SimpleNamespace(node=node)))
        ctx = SimpleNamespace(user_id="user")

        response = await submit_tool_result(
            ToolResultInput(
                session_id="session",
                call_tool_id="call",
                tool_result={"success": 1, "result": "saved"},
                semantic_model_change=receipt,
            ),
            svc,
            ctx,
        )
        assert response.success is True
        with tracker.activate():
            result = await proxy.on_invoke_tool(SimpleNamespace(tool_call_id="call"), json.dumps({"path": requested}))
        assert result == {"success": 1, "result": "saved", "error": None}
        assert tracker.changes() == ([{**receipt, "changeType": "added"}] if matching_path else [])

    @pytest.mark.asyncio
    async def test_proxy_tool_waits_for_channel(self):
        channel = ToolResultChannel()
        original = registered_test_tool(
            name="test_tool",
            description="A test tool",
            params_json_schema={"type": "object", "properties": {}},
            on_invoke_tool=lambda ctx, args: {"success": 1},
        )
        proxy = create_proxy_tool(original, channel)

        assert proxy.name == "test_tool"
        assert proxy.description == "A test tool"

        ctx = SimpleNamespace(tool_call_id="call_123")

        async def publisher():
            await asyncio.sleep(0.01)
            await channel.publish("call_123", {"success": 1, "result": "proxied"})

        task = asyncio.create_task(publisher())
        result = await proxy.on_invoke_tool(ctx, "{}")
        await task

        assert result == {"success": 1, "result": "proxied"}

    @pytest.mark.asyncio
    async def test_proxy_tool_returns_error_on_timeout(self, monkeypatch):
        """A client that never reports must time out into a failure result."""
        monkeypatch.setattr("datus.tools.proxy.proxy_tool.DEFAULT_RESULT_TIMEOUT", 0.01)
        channel = ToolResultChannel()
        original = registered_test_tool(
            name="write_file",
            description="A test tool",
            params_json_schema={"type": "object", "properties": {}},
            on_invoke_tool=lambda ctx, args: {"success": 1},
        )
        proxy = create_proxy_tool(original, channel)

        ctx = SimpleNamespace(tool_call_id="call_timeout")
        # No publisher — the wait must elapse and surface a failure, not hang.
        result = await proxy.on_invoke_tool(ctx, "{}")

        assert result["success"] == 0
        error = result["error"]
        # The model is the first reader of this string and the only actor that
        # can recover, so it has to be accurate about what is and is not known.
        # The client executes and only then reports: the work may have happened
        # and the report arrived after the waiter settled, or the user may press
        # Accept later and it runs without ever reaching us. Claiming it did not
        # run would send the model off to redo a write that already landed.
        assert "write_file" in error
        assert "UNKNOWN" in error
        assert "expired" in error
        # ``publish`` drops a result whose waiter already settled, so pointing
        # the user at the stale card would promise a recovery that cannot work.
        assert "dropped" in error
        assert "fresh call" in error
        assert result["result"] is None
        # Telemetry distinguishes this from an ordinary tool failure.
        assert ctx._datus_tool_status == "proxy_timeout"

    @pytest.mark.asyncio
    async def test_proxy_tool_returns_error_on_channel_cancel(self):
        """Verify that RuntimeError from channel.cancel_all is caught and returns error dict."""
        channel = ToolResultChannel()
        original = registered_test_tool(
            name="test_tool",
            description="A test tool",
            params_json_schema={"type": "object", "properties": {}},
            on_invoke_tool=lambda ctx, args: {"success": 1},
        )
        proxy = create_proxy_tool(original, channel)

        ctx = SimpleNamespace(tool_call_id="call_cancel")

        async def cancel_after_delay():
            await asyncio.sleep(0.01)
            channel.cancel_all("stream ended")

        task = asyncio.create_task(cancel_after_delay())
        result = await proxy.on_invoke_tool(ctx, "{}")
        await task

        assert result["success"] == 0
        assert "stream ended" in result["error"]
        assert result["result"] is None

    @pytest.mark.asyncio
    async def test_proxy_tool_uses_tool_call_id(self):
        channel = ToolResultChannel()
        original = registered_test_tool(
            name="tool",
            description="Tool",
            params_json_schema={"type": "object"},
            on_invoke_tool=lambda ctx, args: {},
        )
        proxy = create_proxy_tool(original, channel)

        ctx = SimpleNamespace(tool_call_id="call_abc123")

        async def publisher():
            await asyncio.sleep(0.05)
            await channel.publish("call_abc123", {"success": 1})

        task = asyncio.create_task(publisher())
        result = await proxy.on_invoke_tool(ctx, "{}")
        await task
        assert result == {"success": 1}

    def test_proxy_tool_preserves_strict_json_schema(self) -> None:
        channel = ToolResultChannel()
        original = registered_test_tool(
            name="tool",
            description="Tool",
            params_json_schema={"type": "object"},
            on_invoke_tool=lambda ctx, args: {},
            strict_json_schema=False,
        )

        proxy = create_proxy_tool(original, channel)

        assert proxy.strict_json_schema is False


# ---------------------------------------------------------------------------
# Tests: apply_proxy_tools
# ---------------------------------------------------------------------------


@pytest.mark.ci
class TestApplyProxyToolsWithExplicitChannel:
    """Tests for apply_proxy_tools with the optional channel parameter."""

    @pytest.mark.asyncio
    async def test_partial_refresh_preserves_existing_tools_and_proxy_membership(self):
        async def local_invoke(ctx, args):
            raise AssertionError("Newly proxied tools must run on the client")

        read_file, execute_sql, search_metrics = [
            registered_test_tool(
                name=name,
                description=name,
                params_json_schema={"type": "object"},
                on_invoke_tool=local_invoke,
            )
            for name in ("read_file", "execute_sql", "search_metrics")
        ]
        channel = ToolResultChannel()
        node = SimpleNamespace(tools=[read_file, execute_sql], tool_channel=channel, tool_registry=ToolRegistry())
        apply_proxy_tools(node, ["read_file"])
        existing_read = node.tools[0]
        node.tools.append(search_metrics)
        apply_proxy_tools(node, ["*"], only_tool_names={"search_metrics"})

        assert node.tools[0] is existing_read
        assert node.tools[1] is execute_sql
        assert node.proxied_tool_names == {"read_file", "search_metrics"}
        client_result = {"success": 1, "result": ["net"]}
        await channel.publish("new-context", client_result)
        result = await node.tools[2].on_invoke_tool(SimpleNamespace(tool_call_id="new-context"), "{}")
        assert result == client_result

    def test_uses_explicit_channel(self):
        """When channel is passed, proxy tools use that channel instead of node.tool_channel."""
        original_invoke = MagicMock()
        tool_a = registered_test_tool(
            name="read_file",
            description="Read a file",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )

        node_channel = ToolResultChannel()
        explicit_channel = ToolResultChannel()

        node = SimpleNamespace(
            tools=[tool_a],
            tool_channel=node_channel,
            tool_registry=ToolRegistry(),
            proxy_tool_patterns=None,
        )

        apply_proxy_tools(node, ["*"], channel=explicit_channel)

        # Tool should be proxied
        assert node.tools[0].on_invoke_tool is not original_invoke

    @pytest.mark.asyncio
    async def test_nested_web_proxies_receive_results_from_the_root_channel(self):
        """Route nested web proxy results through the root session channel."""
        root_channel = ToolResultChannel()
        parent_channel = root_channel
        for _ in range(3):
            tool = registered_test_tool(
                name="write_file",
                description="Write a file",
                params_json_schema={"type": "object"},
                on_invoke_tool=MagicMock(),
            )
            node = SimpleNamespace(
                tools=[tool],
                tool_channel=ToolResultChannel(),
                tool_registry=ToolRegistry({"write_file": "filesystem_tools"}),
                agent_config=SimpleNamespace(_client_source="web"),
            )
            apply_proxy_tools(node, ["write_file"], channel=parent_channel)
            parent_channel = node.tool_channel

        # tool_result reaches only the root session, even for a deep descendant.
        await root_channel.publish("nested-file-call", {"success": 1, "result": "written"})
        result = await asyncio.wait_for(
            node.tools[0].on_invoke_tool(SimpleNamespace(tool_call_id="nested-file-call"), "{}"), timeout=0.1
        )
        assert result == {"success": 1, "result": "written"}

    @pytest.mark.asyncio
    async def test_proxy_tool_receives_from_explicit_channel(self):
        """Proxy tool created with explicit channel can receive results from it."""
        original_invoke = MagicMock()
        tool_a = registered_test_tool(
            name="read_file",
            description="Read a file",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )

        node_channel = ToolResultChannel()
        explicit_channel = ToolResultChannel()

        node = SimpleNamespace(
            tools=[tool_a],
            tool_channel=node_channel,
            tool_registry=ToolRegistry(),
            proxy_tool_patterns=None,
        )

        apply_proxy_tools(node, ["*"], channel=explicit_channel)

        ctx = SimpleNamespace(tool_call_id="call_explicit")

        async def publisher():
            await asyncio.sleep(0.01)
            await explicit_channel.publish("call_explicit", {"success": 1, "result": "from_explicit"})

        task = asyncio.create_task(publisher())
        result = await node.tools[0].on_invoke_tool(ctx, "{}")
        await task

        assert result == {"success": 1, "result": "from_explicit"}

    def test_none_channel_falls_back_to_node_channel(self):
        """When channel=None, proxy tools use node.tool_channel (backward compatible)."""
        original_invoke = MagicMock()
        tool_a = registered_test_tool(
            name="read_file",
            description="Read a file",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )

        node = SimpleNamespace(
            tools=[tool_a],
            tool_channel=ToolResultChannel(),
            tool_registry=ToolRegistry(),
            proxy_tool_patterns=None,
        )

        apply_proxy_tools(node, ["*"], channel=None)

        # Tool should still be proxied
        assert node.tools[0].on_invoke_tool is not original_invoke

    def test_stores_patterns_on_node(self):
        """apply_proxy_tools stores the patterns on node.proxy_tool_patterns."""
        node = SimpleNamespace(
            tools=[],
            tool_channel=ToolResultChannel(),
            tool_registry=ToolRegistry(),
            proxy_tool_patterns=None,
        )

        apply_proxy_tools(node, ["filesystem_tools.*", "read_file"])

        assert node.proxy_tool_patterns == ["filesystem_tools.*", "read_file"]


@pytest.mark.ci
class TestApplyProxyTools:
    def test_replaces_matching_tools(self):
        original_invoke = MagicMock()
        tool_a = registered_test_tool(
            name="read_file",
            description="Read a file",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )
        tool_b = registered_test_tool(
            name="execute_sql",
            description="Execute SQL",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )

        node = SimpleNamespace(
            tools=[tool_a, tool_b],
            tool_channel=ToolResultChannel(),
            tool_registry=ToolRegistry({"read_file": "filesystem_tools", "execute_sql": "db_tools"}),
        )

        apply_proxy_tools(node, ["filesystem_tools.*"])

        # read_file should be proxied (different on_invoke_tool)
        assert node.tools[0].name == "read_file"
        assert node.tools[0].on_invoke_tool is not original_invoke

        # execute_sql should be unchanged
        assert node.tools[1].name == "execute_sql"
        assert node.tools[1].on_invoke_tool is original_invoke

    def test_web_source_proxies_all_filesystem_writes(self):
        """The 'web' source proxies write_file/edit_file/delete_file (the
        client-owned write subset) while leaving read-only fs tools server-side.
        Mirrors the pattern list applied in ChatTaskManager._run_loop."""
        original_invoke = MagicMock()

        def _fs_tool(name):
            return registered_test_tool(
                name=name,
                description=name,
                params_json_schema={"type": "object"},
                on_invoke_tool=original_invoke,
            )

        tools = [_fs_tool(n) for n in ("write_file", "edit_file", "delete_file", "read_file")]
        node = SimpleNamespace(
            tools=tools,
            tool_channel=ToolResultChannel(),
            tool_registry=ToolRegistry(
                {
                    "write_file": "filesystem_tools",
                    "edit_file": "filesystem_tools",
                    "delete_file": "filesystem_tools",
                    "read_file": "filesystem_tools",
                }
            ),
            proxy_tool_patterns=None,
        )

        apply_proxy_tools(node, ["write_file", "edit_file", "delete_file"])

        by_name = {t.name: t for t in node.tools}
        assert by_name["write_file"].on_invoke_tool is not original_invoke
        assert by_name["edit_file"].on_invoke_tool is not original_invoke
        assert by_name["delete_file"].on_invoke_tool is not original_invoke
        # read_file is not in the write subset and must stay server-side.
        assert by_name["read_file"].on_invoke_tool is original_invoke
        assert node.proxied_tool_names == {"write_file", "edit_file", "delete_file"}

    def test_non_function_tools_preserved(self):
        non_func_tool = MagicMock(spec=["name"])
        non_func_tool.name = "mcp_tool"

        func_tool = registered_test_tool(
            name="read_file",
            description="Read",
            params_json_schema={"type": "object"},
            on_invoke_tool=MagicMock(),
        )

        node = SimpleNamespace(
            tools=[non_func_tool, func_tool],
            tool_channel=ToolResultChannel(),
            tool_registry=ToolRegistry(),
        )

        apply_proxy_tools(node, ["*"])

        # non-FunctionTool should be preserved as-is
        assert node.tools[0] is non_func_tool
        # FunctionTool should be proxied
        assert node.tools[1].name == "read_file"


# ---------------------------------------------------------------------------
# Tests: FS-dependent node exclusion
# ---------------------------------------------------------------------------


@pytest.mark.ci
class TestFsDependentNodeExclusion:
    """Filesystem-dependent nodes auto-exclude filesystem_tools from proxying."""

    @pytest.mark.parametrize("node_name", sorted(_FS_DEPENDENT_NODES))
    def test_filesystem_tools_not_proxied_on_fs_dependent_node(self, node_name):
        """filesystem_tools category tools are NOT proxied on fs-dependent nodes."""
        original_invoke = MagicMock()
        write_file = registered_test_tool(
            name="write_file",
            description="Write a file",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )
        read_file = registered_test_tool(
            name="read_file",
            description="Read a file",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )

        node = SimpleNamespace(
            tools=[write_file, read_file],
            tool_channel=ToolResultChannel(),
            tool_registry=ToolRegistry({"write_file": "filesystem_tools", "read_file": "filesystem_tools"}),
            proxy_tool_patterns=None,
            get_node_name=lambda: node_name,
        )

        apply_proxy_tools(node, ["*"])

        # Both filesystem tools should remain un-proxied
        assert node.tools[0].on_invoke_tool is original_invoke
        assert node.tools[1].on_invoke_tool is original_invoke

    @pytest.mark.parametrize("node_name", sorted(_FS_DEPENDENT_NODES))
    def test_non_filesystem_tools_still_proxied_on_fs_dependent_node(self, node_name):
        """Non-filesystem tools are still proxied on fs-dependent nodes."""
        original_invoke = MagicMock()
        write_file = registered_test_tool(
            name="write_file",
            description="Write a file",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )
        execute_sql = registered_test_tool(
            name="execute_sql",
            description="Execute SQL",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )

        node = SimpleNamespace(
            tools=[write_file, execute_sql],
            tool_channel=ToolResultChannel(),
            tool_registry=ToolRegistry({"write_file": "filesystem_tools", "execute_sql": "db_tools"}),
            proxy_tool_patterns=None,
            get_node_name=lambda: node_name,
        )

        apply_proxy_tools(node, ["*"])

        # write_file (filesystem_tools) should NOT be proxied
        assert node.tools[0].on_invoke_tool is original_invoke
        # execute_sql (db_tools) should be proxied
        assert node.tools[1].on_invoke_tool is not original_invoke

    def test_filesystem_tools_proxied_on_non_fs_dependent_node(self):
        """On non-fs-dependent nodes, filesystem_tools are proxied normally (regression)."""
        original_invoke = MagicMock()
        write_file = registered_test_tool(
            name="write_file",
            description="Write a file",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )

        node = SimpleNamespace(
            tools=[write_file],
            tool_channel=ToolResultChannel(),
            tool_registry=ToolRegistry({"write_file": "filesystem_tools"}),
            proxy_tool_patterns=None,
            get_node_name=lambda: "gen_sql",
        )

        apply_proxy_tools(node, ["filesystem_tools.*"])

        # Should be proxied on a non-fs-dependent node
        assert node.tools[0].on_invoke_tool is not original_invoke

    def test_node_without_get_node_name_proxied_normally(self):
        """Nodes without get_node_name method have all tools proxied normally."""
        original_invoke = MagicMock()
        write_file = registered_test_tool(
            name="write_file",
            description="Write a file",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )

        node = SimpleNamespace(
            tools=[write_file],
            tool_channel=ToolResultChannel(),
            tool_registry=ToolRegistry({"write_file": "filesystem_tools"}),
            proxy_tool_patterns=None,
        )

        apply_proxy_tools(node, ["*"])

        # Should be proxied since node has no get_node_name
        assert node.tools[0].on_invoke_tool is not original_invoke


# ---------------------------------------------------------------------------
# Tests: proxied_tool_names exposure for PermissionHooks bypass
# ---------------------------------------------------------------------------


@pytest.mark.ci
class TestProxiedToolNames:
    """``apply_proxy_tools`` records actually-wrapped tool names on the node."""

    def _make_node(self, tools, registry=None, node_name=None, proxied_attr="missing"):
        kwargs = {
            "tools": tools,
            "tool_channel": ToolResultChannel(),
            "tool_registry": registry or ToolRegistry(),
            "proxy_tool_patterns": None,
        }
        if node_name is not None:
            kwargs["get_node_name"] = lambda: node_name
        if proxied_attr == "set":
            kwargs["proxied_tool_names"] = set()
        node = SimpleNamespace(**kwargs)
        return node

    def test_records_wrapped_tool_names(self):
        original_invoke = MagicMock()
        read_file = registered_test_tool(
            name="read_file",
            description="Read",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )
        execute_sql = registered_test_tool(
            name="execute_sql",
            description="SQL",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )

        node = self._make_node(
            [read_file, execute_sql],
            registry=ToolRegistry({"read_file": "filesystem_tools", "execute_sql": "db_tools"}),
        )

        apply_proxy_tools(node, ["filesystem_tools.*"])

        # Only the wrapped tool's name is recorded.
        assert node.proxied_tool_names == {"read_file"}

    def test_excludes_fs_dependent_skipped_tools(self):
        original_invoke = MagicMock()
        write_file = registered_test_tool(
            name="write_file",
            description="Write",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )
        execute_sql = registered_test_tool(
            name="execute_sql",
            description="SQL",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )

        # semantic_modeling is in _FS_DEPENDENT_NODES — write_file must NOT be
        # proxied or recorded, but execute_sql still is.
        node = self._make_node(
            [write_file, execute_sql],
            registry=ToolRegistry({"write_file": "filesystem_tools", "execute_sql": "db_tools"}),
            node_name="semantic_modeling",
        )

        apply_proxy_tools(node, ["*"])

        assert node.proxied_tool_names == {"execute_sql"}

    def test_excludes_non_function_tools(self):
        non_func_tool = MagicMock(spec=["name"])
        non_func_tool.name = "mcp_tool"
        read_file = registered_test_tool(
            name="read_file",
            description="Read",
            params_json_schema={"type": "object"},
            on_invoke_tool=MagicMock(),
        )

        node = self._make_node(
            [non_func_tool, read_file],
            registry=ToolRegistry({"read_file": "filesystem_tools"}),
        )

        apply_proxy_tools(node, ["*"])

        # Non-FunctionTool instances are kept as-is and therefore NOT recorded.
        assert node.proxied_tool_names == {"read_file"}

    def test_subsequent_calls_overwrite(self):
        original_invoke = MagicMock()
        read_file = registered_test_tool(
            name="read_file",
            description="Read",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )
        execute_sql = registered_test_tool(
            name="execute_sql",
            description="SQL",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )

        node = self._make_node(
            [read_file, execute_sql],
            registry=ToolRegistry({"read_file": "filesystem_tools", "execute_sql": "db_tools"}),
        )

        apply_proxy_tools(node, ["filesystem_tools.*"])
        assert node.proxied_tool_names == {"read_file"}

        apply_proxy_tools(node, ["db_tools.*"])
        # The second call resets the set: only db_tools matches now.
        assert node.proxied_tool_names == {"execute_sql"}

    def test_mutates_existing_set_reference(self):
        """When node already exposes a set, ``apply_proxy_tools`` updates it in
        place so PermissionHooks built earlier still observes the latest names.
        """
        original_invoke = MagicMock()
        read_file = registered_test_tool(
            name="read_file",
            description="Read",
            params_json_schema={"type": "object"},
            on_invoke_tool=original_invoke,
        )

        node = self._make_node(
            [read_file],
            registry=ToolRegistry({"read_file": "filesystem_tools"}),
            proxied_attr="set",
        )
        held_reference = node.proxied_tool_names

        apply_proxy_tools(node, ["filesystem_tools.*"])

        assert node.proxied_tool_names is held_reference
        assert held_reference == {"read_file"}


def test_semantic_editors_keep_server_state_when_proxy_patterns_match(tmp_path):
    """Object edits share local target revisions and must not be sent to the client."""
    from datus.tools.func_tool.semantic_model_filesystem_tools import SemanticModelFilesystemTools

    tools = SemanticModelEditingTools(SemanticModelFilesystemTools(root_path=str(tmp_path)).workspace).available_tools()
    registry = ToolRegistry()
    registry.register_tools("semantic_tools", tools)
    node = SimpleNamespace(
        tools=list(tools),
        tool_channel=ToolResultChannel(),
        tool_registry=registry,
        get_node_name=lambda: "semantic_modeling",
    )
    apply_proxy_tools(node, ["semantic_tools.*"])
    assert node.proxied_tool_names == set()
    assert all(before is after for before, after in zip(tools, node.tools))
