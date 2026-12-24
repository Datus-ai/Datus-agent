"""Check the managed CLI lifecycle with an offline, provider-independent wheel."""

import json
import sys
import zipfile
from types import SimpleNamespace

import pytest
from starlette.requests import Request

from datus.api.auth.header_context_provider import HeaderContextProvider
from datus.api.routes.chat_routes import _policy_context_pre_check
from datus.plugins import registry, store
from datus.tools.policy_runtime import PolicyRuntime
from datus.utils.path_manager import DatusPathManager, reset_path_manager, set_current_path_manager

DEMO = """
from types import SimpleNamespace


def create_runtime(profile):
    def validate_context(context):
        return SimpleNamespace(allowed=context.get("project") == profile["project"], reason="Wrong project")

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
        f"{dist}/entry_points.txt": "[datus.plugins]\nwheel-demo = datus_demo_plugin\n",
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
async def test_managed_plugin_checks_request_context(managed_plugin_runtime, wheel, monkeypatch):
    """Exercise a real plugin hook without any external policy package or service."""
    managed_plugin_runtime.install(wheel)
    token = set_current_path_manager(DatusPathManager(datus_home=managed_plugin_runtime.home / ".datus"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    try:
        store.activate({"wheel-demo"})
        config = SimpleNamespace(
            active_plugin_names=lambda: {"wheel-demo"},
            get_plugin_profile=lambda name: {"project": "blue"},
        )
        assert PolicyRuntime(config).runtime_names == ("wheel-demo",)
        service = SimpleNamespace(agent_config=config)
        for project in ("blue", "red"):
            request = Request(
                {
                    "type": "http",
                    "headers": [
                        (b"x-datus-user-id", b"user-1"),
                        (b"x-datus-policy-context", json.dumps({"project": project}).encode()),
                    ],
                }
            )
            ctx = await HeaderContextProvider().authenticate(request)
            assert ctx.policy_context == {"project": project}
            outcome = _policy_context_pre_check(service, ctx)
            if project == "blue":
                assert outcome is None
            else:
                assert not outcome.allow and outcome.error_type == "POLICY_CONTEXT_REJECTED"
    finally:
        reset_path_manager(token)
        sys.modules.pop("datus_demo_plugin", None)
        registry.invalidate_plugin_cache()
