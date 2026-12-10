"""Tests for datus.api.services.mcp_service — MCP tool management."""

import json
from pathlib import Path

import pytest

from datus.api.models.base_models import Result
from datus.api.models.mcp_models import AddServerInput, ToolFilterInput
from datus.api.services.mcp_service import MCPService


class TestMCPServiceInit:
    """Tests for MCPService initialization."""

    def test_init_with_real_config(self, real_agent_config):
        """MCPService initializes with real agent config."""
        svc = MCPService(agent_config=real_agent_config)
        assert isinstance(svc, MCPService)
        assert svc.manager.config_path == Path(real_agent_config.home) / "conf" / ".mcp.json"


class TestMCPServiceListServers:
    """Tests for list_servers."""

    def test_list_servers_returns_result(self, real_agent_config):
        """list_servers returns a Result object."""
        svc = MCPService(agent_config=real_agent_config)
        result = svc.list_servers()
        assert result.success is True

    def test_list_servers_with_type_filter(self, real_agent_config):
        """list_servers with type filter returns Result."""
        svc = MCPService(agent_config=real_agent_config)
        result = svc.list_servers(server_type="stdio")
        assert result.success is True

    def test_list_servers_returns_dict_data(self, real_agent_config):
        """list_servers data is a dict (possibly empty)."""
        svc = MCPService(agent_config=real_agent_config)
        result = svc.list_servers()
        assert isinstance(result.data, dict)

    @pytest.mark.parametrize("source", ["file", "host"])
    def test_list_masks_header_values_without_changing_connection_config(self, real_agent_config, source):
        headers = {"Authorization": "Bearer fixture-secret", "X-Custom": "fixture-custom"}
        servers = {"remote": {"type": "http", "url": "https://example.org/mcp", "headers": headers}}
        config_path = Path(real_agent_config.home) / "conf" / ".mcp.json"
        if source == "file":
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
        else:
            real_agent_config.services.mcp_servers = servers

        service = MCPService(agent_config=real_agent_config)
        result = service.list_servers(server_type="http")

        assert result.success is True
        assert result.data["total"] == 1
        listed_server = result.data["servers"][0]
        assert listed_server["name"] == "remote"
        assert listed_server["headers"].keys() == headers.keys()
        assert not set(headers.values()).intersection(listed_server["headers"].values())
        assert service.manager.get_server_config("remote").headers == headers
        if source == "file":
            assert json.loads(config_path.read_text(encoding="utf-8"))["mcpServers"] == servers
        else:
            assert not config_path.exists()


class TestMCPServiceAddRemoveServer:
    """Tests for add_server and remove_server."""

    def test_add_server_stdio(self, real_agent_config):
        """add_server creates a new stdio server config."""
        svc = MCPService(agent_config=real_agent_config)
        request = AddServerInput(
            name="test_server",
            type="stdio",
            command="echo",
            args=["hello"],
        )
        result = svc.add_server(request)
        assert result.success is True

    def test_add_server_masks_header_values_in_response_only(self, real_agent_config):
        service = MCPService(agent_config=real_agent_config)
        headers = {"Authorization": "Bearer ${MCP_TEST_TOKEN}"}
        request = AddServerInput(name="remote", type="http", url="https://example.org/mcp", headers=headers)

        result = service.add_server(request)

        assert result.success is True
        assert result.data["server"]["headers"] == dict.fromkeys(headers, "[REDACTED]")
        assert service.manager.get_server_config("remote").headers == headers
        persisted = json.loads(service.manager.config_path.read_text(encoding="utf-8"))
        assert persisted["mcpServers"]["remote"]["headers"] == headers

    def test_remove_server(self, real_agent_config):
        """remove_server removes a server config."""
        svc = MCPService(agent_config=real_agent_config)
        svc.add_server(AddServerInput(name="to_remove", type="stdio", command="echo"))
        result = svc.remove_server("to_remove")
        assert result.success is True

    def test_remove_nonexistent_server(self, real_agent_config):
        """remove_server for nonexistent server returns error."""
        svc = MCPService(agent_config=real_agent_config)
        result = svc.remove_server("ghost_server")
        assert result.success is False


class TestMCPServiceToolFilter:
    """Tests for tool filter operations."""

    def test_get_tool_filter_nonexistent(self, real_agent_config):
        """get_tool_filter for nonexistent server returns error."""
        svc = MCPService(agent_config=real_agent_config)
        result = svc.get_tool_filter("nonexistent")
        assert result.success is False

    def test_remove_tool_filter_nonexistent(self, real_agent_config):
        """remove_tool_filter for nonexistent server returns error."""
        svc = MCPService(agent_config=real_agent_config)
        result = svc.remove_tool_filter("nonexistent")
        assert result.success is False

    def test_set_tool_filter_nonexistent(self, real_agent_config):
        """set_tool_filter for nonexistent server returns error."""
        svc = MCPService(agent_config=real_agent_config)
        result = svc.set_tool_filter("nonexistent", ToolFilterInput(allowed_tools=["tool1"]))
        assert result.success is False


@pytest.mark.asyncio
class TestMCPServiceAsync:
    """Tests for async MCP operations."""

    async def test_check_connectivity_nonexistent(self, real_agent_config):
        """check_connectivity for nonexistent server returns error."""
        svc = MCPService(agent_config=real_agent_config)
        result = await svc.check_connectivity("nonexistent_server")
        assert result.success is False

    async def test_list_tools_nonexistent(self, real_agent_config):
        """list_tools for nonexistent server returns error."""
        svc = MCPService(agent_config=real_agent_config)
        result = await svc.list_tools("nonexistent_server")
        assert result.success is False

    async def test_call_tool_nonexistent(self, real_agent_config):
        """call_tool for nonexistent server returns error."""
        from datus.api.models.mcp_models import CallToolInput

        svc = MCPService(agent_config=real_agent_config)
        result = await svc.call_tool("nonexistent", "some_tool", CallToolInput())
        assert result.success is False


class TestMCPServiceWithServer:
    """Tests for MCP operations with a real added server."""

    def test_full_server_lifecycle(self, real_agent_config):
        """Add server, list, get filter, remove filter, remove server."""
        svc = MCPService(agent_config=real_agent_config)

        # Add server
        add_result = svc.add_server(AddServerInput(name="lifecycle_srv", type="stdio", command="echo"))
        assert add_result.success is True

        # List servers should include it
        list_result = svc.list_servers()
        assert list_result.success is True
        assert "lifecycle_srv" in str(list_result.data)

        # Get tool filter (should work now that server exists)
        filter_result = svc.get_tool_filter("lifecycle_srv")
        assert isinstance(filter_result, Result)
        assert filter_result.success is True
        assert filter_result.data["filter"] is None

        # Set tool filter
        set_result = svc.set_tool_filter("lifecycle_srv", ToolFilterInput(allowed_tools=["tool_a"]))
        assert set_result.success is True
        assert set_result.data["filter"]["allowed_tool_names"] == ["tool_a"]

        # Remove tool filter
        rm_filter_result = svc.remove_tool_filter("lifecycle_srv")
        assert rm_filter_result.success is True
        assert rm_filter_result.data == {
            "server_name": "lifecycle_srv",
            "message": "Tool filter removed",
        }

        # Remove server
        rm_result = svc.remove_server("lifecycle_srv")
        assert rm_result.success is True

    def test_add_server_duplicate(self, real_agent_config):
        """add_server with duplicate name returns error."""
        svc = MCPService(agent_config=real_agent_config)
        svc.add_server(AddServerInput(name="dup_srv", type="stdio", command="echo"))
        result = svc.add_server(AddServerInput(name="dup_srv", type="stdio", command="echo"))
        assert result.success is False
        # Clean up
        svc.remove_server("dup_srv")
