"""Check the managed CLI lifecycle with an offline, provider-independent wheel."""

import json
import sys
import zipfile
from unittest.mock import Mock

import duckdb
import pytest
import yaml

from datus.api.services.datus_service import DatusService
from datus.configuration.agent_config import AgentConfig, NodeConfig
from datus.plugins import registry, store
from datus.tools.policy_runtime import PolicyRuntime
from datus.utils.path_manager import DatusPathManager, reset_path_manager, set_current_path_manager
from tests.helpers.product_acceptance import ModelServer, answer, isolated_connectors
from tests.integration.api.test_api_chat import chat_http_client, find_event, parse_sse_body

DEMO = """
from pathlib import Path
from types import SimpleNamespace


def skill_directory():
    return Path(__file__).parent / "skills"


def create_runtime(profile):
    def validate_context(context):
        return SimpleNamespace(allowed=context == {"project": profile["project"]}, reason="Wrong project")

    return SimpleNamespace(validate_context=validate_context)
"""


@pytest.fixture
def wheel(tmp_path):
    wheel = tmp_path / "datus_demo_plugin-1.0.0-py3-none-any.whl"
    dist = "datus_demo_plugin-1.0.0.dist-info"
    payload = {
        "datus_demo_plugin/__init__.py": DEMO,
        "datus_demo_plugin/datus-plugin.yml": "manifest_version: 1\npolicy_runtime: datus_demo_plugin:create_runtime\n",
        f"{dist}/METADATA": "Metadata-Version: 2.1\nName: datus-demo-plugin\nVersion: 1.0.0\n",
        f"{dist}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        "datus_demo_plugin/skills/demo/SKILL.md": "---\nname: demo\ndescription: Demo skill\n---\nDemo",
        f"{dist}/entry_points.txt": (
            "[datus.plugins]\nwheel-demo = datus_demo_plugin\n"
            "[datus.skills]\nwheel-demo = datus_demo_plugin:skill_directory\n"
        ),
    }
    with zipfile.ZipFile(wheel, "w") as archive:
        for path, content in payload.items():
            archive.writestr(path, content)
        archive.writestr(f"{dist}/RECORD", "".join(f"{path},,\n" for path in [*payload, f"{dist}/RECORD"]))

    return wheel


@pytest.mark.nightly
def test_managed_wheel_lifecycle(managed_plugin_runtime, wheel):
    runtime = managed_plugin_runtime
    assert "wheel-demo" not in runtime.run("plugin", "list").stdout
    runtime.install(wheel)
    assert "wheel-demo" in runtime.run("plugin", "list").stdout
    runtime.run("plugin", "uninstall", "wheel-demo")
    assert "wheel-demo" not in runtime.run("plugin", "list").stdout


@pytest.mark.nightly
@pytest.mark.asyncio
async def test_managed_plugin_checks_request_context(managed_plugin_runtime, wheel, monkeypatch, tmp_path):
    """Exercise a real plugin hook without any external policy package or service."""
    managed_plugin_runtime.install(wheel)
    token = set_current_path_manager(DatusPathManager(datus_home=managed_plugin_runtime.home / ".datus"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    try:
        monkeypatch.setattr(registry, "monotonic", lambda: 1)
        # Warm discovery before the CLI-installed wheel becomes visible in this process.
        assert not registry.entry_points_for_group("datus.skills", "wheel-demo")
        store.activate({"wheel-demo"})
        (adapter,) = registry.entry_points_for_group("datus.skills", "wheel-demo")
        skills = adapter.load()()
        assert (skills / "demo" / "SKILL.md").is_file()
        database = tmp_path / "example.duckdb"
        with duckdb.connect(str(database)) as db:
            db.execute("CREATE TABLE example (id INTEGER)")
        with isolated_connectors(), ModelServer().running() as server:
            settings = {
                "home": str(managed_plugin_runtime.home / ".datus"),
                "project_name": "managed_wheel",
                "skills": {"directories": []},
                "project_root": str(tmp_path / "workspace"),
                "target": "mock",
                "models": {
                    "mock": {
                        "type": "openai",
                        "api_key": "unused",
                        "model": "core-test-model",
                        "base_url": server.url,
                        "context_length": 262144,
                        "max_tokens": 2048,
                    }
                },
                "services": {"datasources": {"warehouse": {"type": "duckdb", "uri": str(database), "default": True}}},
                "plugins": {"wheel-demo": {"default": {"default": True, "project": "blue"}}},
            }
            path = tmp_path / "agent.yml"
            path.write_text(yaml.safe_dump({"agent": {**settings, "nodes": {"chat": {"model": "mock"}}}}))
            config = AgentConfig(nodes={"chat": NodeConfig(input=None, model="mock")}, **settings)
            config.current_datasource = "warehouse"
            assert str(skills) in config.skills_config.directories
            other = AgentConfig(
                nodes={"chat": NodeConfig(input=None, model="mock")},
                **{**settings, "project_name": "other", "active_plugins": {}},
            )
            assert str(skills) not in other.skills_config.directories
            assert PolicyRuntime(config).runtime_names == ("wheel-demo",)
            service = DatusService(agent_config=config, project_id="managed_wheel")
            # Keep the real stream. A denied request must stop before chat task dispatch,
            # even if a task would fail before making a model request.
            stream_chat = Mock(wraps=service.chat.stream_chat)
            monkeypatch.setattr(service.chat, "stream_chat", stream_chat)
            server.enqueue(answer("Welcome to the project."))
            async with chat_http_client(config, service, config_path=str(path)) as client:

                async def chat(project):
                    response = await client.post(
                        "/api/v1/chat/stream",
                        headers={
                            "X-Datus-User-Id": "user-1",
                            "X-Datus-Policy-Context": json.dumps({"project": project}),
                        },
                        # A greeting skips the independent title request so we can count chat dispatches.
                        json={"message": "Hello", "interactive": False},
                    )
                    assert response.status_code == 200, response.text
                    return response.text

                rejected = await chat("red")
                assert "POLICY_CONTEXT_REJECTED" in rejected, rejected
                stream_chat.assert_not_called()
                assert not server.requests
                events = parse_sse_body(await chat("blue"))
                assert find_event(events, "error") is None, events
                assert find_event(events, "end") is not None, events
                stream_chat.assert_called_once()
                assert len(server.requests) == 1

                # Reuse the same client and user. A successful request must not
                # authorize the next request under a different project context.
                rejected = await chat("red")
                assert "POLICY_CONTEXT_REJECTED" in rejected, rejected
                stream_chat.assert_called_once()
                assert len(server.requests) == 1
        # A CLI uninstall changes the store without editing this process's sys.path.
        managed_plugin_runtime.run("plugin", "uninstall", "wheel-demo")
        monkeypatch.setattr(registry, "monotonic", lambda: 32)
        assert not registry.entry_points_for_group("datus.skills", "wheel-demo")
    finally:
        reset_path_manager(token)
        sys.modules.pop("datus_demo_plugin", None)
        registry.invalidate_plugin_cache()
