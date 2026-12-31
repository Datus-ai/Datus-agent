# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.
"""Exercise the registered web-search tool against a real local HTTP service."""

import asyncio
import json
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import requests
import yaml

from datus.configuration.agent_config import AgentConfig
from datus.tools.func_tool.web_tool import WebTool

pytestmark = [pytest.mark.integration, pytest.mark.component]
_KEY = "synthetic-'\\-context-key"
_CONTEXT_URL = "https://api.context.dev/v1/search"
_TAVILY_URL = "https://api.tavily.com/search"
_ROW = {"title": "SQLite SELECT", "url": "https://sqlite.org/lang_select.html", "description": "Description"}


@pytest.fixture
def search_service(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """Keep the real Requests transport; route only the expected origins locally."""
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("CONTEXT_DEV_API_KEY", raising=False)
    state = SimpleNamespace(
        mode="ok",
        expected_key=_KEY,
        payload={"results": [{**_ROW, "highlights": ["SELECT syntax"]}]},
        calls=[],
        wire=[],
        disconnections=[],
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_CONNECT(self) -> None:
            state.calls.append({"tunnel": self.path})
            self.send_error(403)

        def do_GET(self) -> None:
            state.calls.append({"path": self.path})
            self.send_response(200)
            self.end_headers()

        def do_POST(self) -> None:
            state.calls.append(
                {
                    "path": self.path,
                    "body": json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                    "authorized": self.headers.get("Authorization") == "Bearer " + state.expected_key,
                }
            )
            if state.mode == "timeout":
                time.sleep(0.2)
            if state.mode == "redirect":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/sink")
                self.end_headers()
                return
            status = int(state.mode) if state.mode.isdigit() else 200
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if status != 200 or state.mode == "invalid_json":
                body = repr(_KEY).encode()
            elif self.path == "/tavily":
                body = json.dumps({"results": [{**_ROW, "content": "Existing Tavily result"}]}).encode()
            else:
                body = json.dumps(state.payload).encode()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError) as error:
                state.disconnections.append(type(error).__name__)
                assert state.mode == "timeout", "Unexpected fixture disconnection"

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    # The CLI runs in a child process and does not inherit the patched Requests session.
    monkeypatch.setenv("https_proxy", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    send = requests.Session.send

    def local_send(session: requests.Session, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
        origin = request.url
        if origin in {_CONTEXT_URL, _TAVILY_URL}:
            state.wire.append(
                {"origin": origin, "timeout": kwargs.get("timeout"), "redirects": kwargs["allow_redirects"]}
            )
            if state.mode == "transport_error":
                raise requests.ConnectionError(repr(_KEY))
            request.url = f"http://127.0.0.1:{server.server_port}" + (
                "/context" if origin == _CONTEXT_URL else "/tavily"
            )
            # The production deadline is checked on the normal request. Shorten
            # only this fixture's slow response so CI does not wait 30 seconds.
            if state.mode == "timeout" and kwargs.get("timeout") == 30:
                kwargs["timeout"] = 0.05
        else:
            assert origin == f"http://127.0.0.1:{server.server_port}/sink", "Unexpected search origin"
        kwargs["proxies"] = {}
        return send(session, request, **kwargs)

    monkeypatch.setattr(requests.Session, "send", local_send)
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _web(tmp_path: Path, document: dict[str, Any] | None = None, **kwargs: Any) -> WebTool:
    config = AgentConfig(
        nodes={},
        home=str(tmp_path),
        project_root=str(tmp_path),
        skip_init_dirs=True,
        document=document if document is not None else {"context_dev_api_key": _KEY},
    )
    return WebTool(config, **kwargs)


async def _invoke(web: WebTool, **kwargs: Any) -> dict[str, Any]:
    tools = {tool.name: tool for tool in web.available_tools()}
    assert set(tools) == {"web_search", "web_fetch"}
    return await tools["web_search"].on_invoke_tool(None, json.dumps({"keywords": ["SQLite SELECT syntax"], **kwargs}))


@pytest.mark.asyncio
async def test_context_reaches_registered_tool_and_preserves_canonical_results(search_service, tmp_path):
    search_service.payload = {"results": [{**_ROW, "highlights": ["SELECT syntax", "FROM clause"]}] * 3}
    result = await _invoke(_web(tmp_path), max_results=2, include_domains=["sqlite.org"])
    assert result["success"] == 1, result
    assert result["result"] == {
        "query": "SQLite SELECT syntax",
        "result_count": 2,
        "results": [{"title": _ROW["title"], "url": _ROW["url"], "snippet": "SELECT syntax\nFROM clause", "age": None}]
        * 2,
    }
    assert search_service.calls == [
        {
            "path": "/context",
            "authorized": True,
            "body": {
                "query": "SQLite SELECT syntax",
                "index": {"id": "web", "highlights": {}, "includeDomains": ["sqlite.org"]},
                "limit": 2,
            },
        }
    ]
    assert search_service.wire == [{"origin": _CONTEXT_URL, "timeout": 30, "redirects": False}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload,expected",
    [
        ({"results": []}, []),
        ({"results": [_ROW]}, [{"title": _ROW["title"], "url": _ROW["url"], "snippet": "Description", "age": None}]),
        (
            {"results": [{**_ROW, "highlights": []}]},
            [{"title": _ROW["title"], "url": _ROW["url"], "snippet": "Description", "age": None}],
        ),
        (
            {"results": [{**_ROW, "highlights": ["", ""]}]},
            [{"title": _ROW["title"], "url": _ROW["url"], "snippet": "Description", "age": None}],
        ),
        (
            {"results": [{**_ROW, "highlights": ["  ", "\t\n"]}]},
            [{"title": _ROW["title"], "url": _ROW["url"], "snippet": "Description", "age": None}],
        ),
        (
            {"results": [{**_ROW, "highlights": ["A" * 600]}]},
            [{"title": _ROW["title"], "url": _ROW["url"], "snippet": "A" * 500 + "…", "age": None}],
        ),
    ],
)
async def test_context_valid_empty_and_partial_responses(search_service, tmp_path, payload, expected):
    search_service.payload = payload
    result = await _invoke(_web(tmp_path))
    assert result["success"] == 1, result
    assert result["result"] == {"query": "SQLite SELECT syntax", "result_count": len(expected), "results": expected}
    assert len(search_service.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,payload",
    [
        ("401", {}),
        ("429", {}),
        ("503", {}),
        ("invalid_json", {}),
        ("redirect", {}),
        ("timeout", {"results": [{**_ROW, "highlights": ["Delayed valid result"]}]}),
        ("transport_error", {}),
        ("ok", []),
        ("ok", {}),
        ("ok", {"results": None}),
        ("ok", {"results": [None]}),
        ("ok", {"results": "invalid"}),
        ("ok", {"results": [_ROW, {"title": 42, "url": "https://example.com"}]}),
        ("ok", {"results": [{**_ROW, "highlights": [repr(_KEY), 42]}]}),
    ],
)
async def test_context_failures_are_opaque_and_do_not_fall_through(search_service, tmp_path, caplog, mode, payload):
    search_service.mode = mode
    search_service.payload = payload
    result = await _invoke(_web(tmp_path))
    assert result["success"] == 0, result
    assert "Context" in result["error"]
    assert _KEY not in result["error"]
    assert repr(_KEY) not in result["error"]
    assert [call["path"] for call in search_service.calls] == ([] if mode == "transport_error" else ["/context"])
    rendered = json.dumps(result) + caplog.text
    assert _KEY not in rendered
    assert repr(_KEY) not in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {"keywords": []},
        {"max_results": 0},
        {"max_results": 21},
        {"include_domains": ["example.com"] * 101},
    ],
)
async def test_invalid_context_inputs_do_not_send_requests(search_service, tmp_path, arguments):
    result = await _invoke(_web(tmp_path), **arguments)
    assert result["success"] == 0
    assert search_service.calls == []


@pytest.mark.asyncio
async def test_context_environment_config_reaches_same_native_tool(search_service, tmp_path, monkeypatch):
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", _KEY)
    result = await _invoke(_web(tmp_path, document={"context_dev_api_key": "${CONTEXT_DEV_API_KEY}"}), max_results=1)
    assert result["success"] == 1, result
    assert search_service.calls[0]["body"]["limit"] == 1


@pytest.mark.parametrize("model_reference", [False, True])
def test_ambient_context_environment_requires_explicit_search_setting(
    search_service, tmp_path, monkeypatch, model_reference
):
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", _KEY)
    sections = (
        {"providers": {"openai": {"api_key": "${CONTEXT_DEV_API_KEY}", "base_url": "https://model.invalid/v1"}}}
        if model_reference
        else {}
    )
    config, _ = _load_web_config(tmp_path, {}, **sections)
    assert [tool.name for tool in WebTool(config).available_tools()] == ["web_fetch"]
    assert search_service.calls == []


@pytest.mark.parametrize("value", [None, "", "   ", "${UNSET_CONTEXT_SEARCH_KEY}"])
def test_explicit_disabled_context_key_and_hosted_search_keep_local_tool_hidden(
    search_service, tmp_path, monkeypatch, value
):
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", _KEY)
    monkeypatch.delenv("UNSET_CONTEXT_SEARCH_KEY", raising=False)
    assert [tool.name for tool in _web(tmp_path, document={"context_dev_api_key": value}).available_tools()] == [
        "web_fetch"
    ]
    assert [tool.name for tool in _web(tmp_path, expose_local_search=False).available_tools()] == ["web_fetch"]
    assert search_service.calls == []


@pytest.mark.asyncio
async def test_existing_tavily_key_keeps_priority_on_the_real_wire(search_service, tmp_path):
    result = await _invoke(_web(tmp_path, document={"context_dev_api_key": _KEY, "tavily_api_key": _KEY}))
    assert result["success"] == 1, result
    assert result["result"]["results"][0]["snippet"] == "Existing Tavily result"
    assert [call["path"] for call in search_service.calls] == ["/tavily"]
    assert search_service.wire[0]["origin"] == _TAVILY_URL


@pytest.mark.parametrize(
    "value,variable,preexisting",
    [
        (_KEY, "CONTEXT_DEV_API_KEY", False),
        ("${CUSTOM_CONTEXT_SEARCH_KEY}", "CUSTOM_CONTEXT_SEARCH_KEY", True),
        ("${CUSTOM_CONTEXT_SEARCH_KEY:-" + _KEY + "}", "CUSTOM_CONTEXT_SEARCH_KEY", True),
    ],
)
def test_native_project_export_preserves_context_binding_without_the_key(tmp_path, value, variable, preexisting):
    project = tmp_path / "project"
    config = project / "conf" / "agent.yml"
    config.parent.mkdir(parents=True)
    original = yaml.safe_dump(
        {
            "agent": {
                "home": str(tmp_path / "home"),
                "project_name": "ctx_project",
                "document": {"context_dev_api_key": value},
            }
        }
    ).encode()
    config.write_bytes(original)
    process = subprocess.run(
        [sys.executable, "-c", "from datus.entrypoints import cli_main; cli_main()", "package", "-y"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    with zipfile.ZipFile(project / "ctx_project.zip") as archive:
        entries = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
    assert config.read_bytes() == original
    assert all(_KEY.encode() not in content for content in entries.values())
    assert _KEY not in process.stdout + process.stderr
    assert (
        yaml.safe_load(entries["conf/agent.yml"])["agent"]["document"]["context_dev_api_key"] == "${" + variable + "}"
    )
    assert json.loads(entries["package_manifest.json"])["env_vars"] == [
        {"var": variable, "config_paths": ["document.context_dev_api_key"], "preexisting": preexisting}
    ]


def _load_web_config(tmp_path: Path, document: dict[str, Any], **sections: Any) -> tuple[AgentConfig, Path]:
    from datus.configuration.agent_config_loader import load_agent_config

    config = tmp_path / "agent.yml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        yaml.safe_dump(
            {
                "agent": {
                    "home": str(tmp_path / "home"),
                    "project_root": str(tmp_path / "workspace"),
                    "skip_init_dirs": True,
                    "nodes": {},
                    "document": document,
                    **sections,
                }
            }
        )
    )
    return load_agent_config(config=str(config), action="platform-doc", reload=True), config


@pytest.mark.asyncio
async def test_loaded_context_key_survives_manager_save_reload_and_native_search(search_service, tmp_path):
    from datus.configuration.agent_config_loader import configuration_manager, load_agent_config

    first, config = _load_web_config(tmp_path, {"context_dev_api_key": _KEY, "tavily_api_key": _KEY})
    first_result = await _invoke(WebTool(first))
    assert first_result["success"] == 1
    assert configuration_manager(str(config)).update_item("language", "en")
    second = load_agent_config(config=str(config), action="platform-doc", reload=True)
    second_result = await _invoke(WebTool(second))
    assert second_result["success"] == 1
    assert yaml.safe_load(config.read_text())["agent"]["document"] == {
        "context_dev_api_key": _KEY,
        "tavily_api_key": _KEY,
    }
    assert [call["authorized"] for call in search_service.calls] == [True, True]
    assert [call["path"] for call in search_service.calls] == ["/tavily", "/tavily"]


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [True, 123, ["other-service-key"], "prefix-${UNSET_CONTEXT_SEARCH_KEY}"])
async def test_loaded_invalid_context_credential_never_exposes_search(search_service, tmp_path, monkeypatch, value):
    monkeypatch.delenv("UNSET_CONTEXT_SEARCH_KEY", raising=False)
    config, _ = _load_web_config(tmp_path, {"context_dev_api_key": value})
    assert [tool.name for tool in WebTool(config).available_tools()] == ["web_fetch"]
    assert search_service.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "   ",
        "${UNSET_TAVILY_SEARCH_KEY}",
        "prefix-${UNSET_TAVILY_SEARCH_KEY}",
        True,
        123,
        ["${OTHER_SERVICE_KEY}"],
        {"token": "${OTHER_SERVICE_KEY}"},
    ],
)
async def test_loaded_disabled_tavily_selects_context_despite_ambient_key(search_service, tmp_path, monkeypatch, value):
    monkeypatch.setenv("TAVILY_API_KEY", "synthetic-other-service-key")
    monkeypatch.setenv("OTHER_SERVICE_KEY", "unrelated-synthetic-key")
    monkeypatch.delenv("UNSET_TAVILY_SEARCH_KEY", raising=False)
    config, _ = _load_web_config(tmp_path, {"context_dev_api_key": _KEY, "tavily_api_key": value})
    result = await _invoke(WebTool(config))
    assert result["success"] == 1
    assert [call["path"] for call in search_service.calls] == ["/context"]
    assert search_service.calls[0]["authorized"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("context_environment", [False, True])
async def test_document_platform_retains_cli_api_bootstrap_and_independent_search_authority(
    search_service, tmp_path, monkeypatch, context_environment
):
    import httpx
    from fastapi import FastAPI

    import datus.main
    import datus.storage.document
    import datus.storage.document.doc_init as doc_init
    from datus.api.deps import service_request
    from datus.api.routes.kb_routes import router
    from datus.api.services.kb_service import KbService

    if context_environment:
        monkeypatch.setenv("CONTEXT_DEV_API_KEY", _KEY)
    platform = "context_dev_api_key"
    source = {platform: {"type": "github", "source": "example/public-docs", "github_token": "github-only-key"}}
    config, path = _load_web_config(tmp_path, source)
    web = WebTool(config)
    if "web_search" in {tool.name for tool in web.available_tools()}:
        await _invoke(web)
    received = []

    def document_boundary(*, platform, cfg, **kwargs):
        # Observe the actual bootstrap consumer before network/index work.
        received.append((platform, cfg.type, cfg.source, cfg.github_token))
        return doc_init.InitResult(platform, "fixture", cfg.source, 0, 0, True, [], 0)

    monkeypatch.setattr(doc_init, "init_platform_docs", document_boundary)
    monkeypatch.setattr(datus.storage.document, "init_platform_docs", document_boundary)
    app = FastAPI()
    app.include_router(router)
    service = SimpleNamespace(agent_config=config, kb=KbService(config))
    app.dependency_overrides[service_request] = lambda: service
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
        response = await client.post("/api/v1/kb/bootstrap-docs", json={"platform": platform})
    monkeypatch.setattr(sys, "argv", ["datus-agent", "platform-doc", "--config", str(path), "--platform", platform])
    assert datus.main.main() == 0
    assert response.status_code == 200
    assert received == [(platform, "github", "example/public-docs", "github-only-key")] * 2
    assert search_service.calls == []


@pytest.mark.asyncio
async def test_native_export_reimport_keeps_model_and_context_credentials_separate(
    search_service, tmp_path, monkeypatch
):
    project = tmp_path / "project"
    config = project / "conf" / "agent.yml"
    config.parent.mkdir(parents=True)
    original = yaml.safe_dump(
        {
            "agent": {
                "home": str(tmp_path / "home"),
                "project_name": "separate_keys",
                "providers": {"openai": {"api_key": "${CONTEXT_DEV_API_KEY}"}},
                "document": {"context_dev_api_key": _KEY},
            }
        }
    ).encode()
    config.write_bytes(original)
    process = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", "from datus.entrypoints import cli_main; cli_main()", "package", "-y"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    with zipfile.ZipFile(project / "separate_keys.zip") as archive:
        entries = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
    agent = yaml.safe_load(entries["conf/agent.yml"])["agent"]
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", "synthetic-model-only-key")
    monkeypatch.setenv("CONTEXT_DEV_API_KEY_2", _KEY)
    received, _ = _load_web_config(tmp_path / "received", agent["document"], providers=agent["providers"])
    result = await _invoke(WebTool(received))
    received.set_provider_catalog({"providers": {"openai": {"type": "openai", "models": ["gpt-4.1"]}}})
    assert received.resolve_model_ref("openai/gpt-4.1").api_key == "synthetic-model-only-key"
    assert result["success"] == 1
    assert search_service.calls[0]["path"] == "/context"
    assert search_service.calls[0]["authorized"] is True
    assert agent["providers"]["openai"]["api_key"] == "${CONTEXT_DEV_API_KEY}"
    assert agent["document"]["context_dev_api_key"] == "${CONTEXT_DEV_API_KEY_2}"
    assert config.read_bytes() == original
    assert all(_KEY.encode() not in content for content in entries.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_tavily", [False, True])
async def test_loaded_valid_tavily_authority_keeps_precedence(search_service, tmp_path, monkeypatch, explicit_tavily):
    monkeypatch.setenv("TAVILY_API_KEY", _KEY)
    document = {"context_dev_api_key": _KEY}
    if explicit_tavily:
        document["tavily_api_key"] = _KEY
    config, _ = _load_web_config(tmp_path, document)
    result = await _invoke(WebTool(config))
    assert result["success"] == 1
    assert [call["path"] for call in search_service.calls] == ["/tavily"]


@pytest.mark.asyncio
async def test_loaded_tavily_failure_does_not_switch_provider(search_service, tmp_path):
    search_service.mode = "401"
    config, _ = _load_web_config(tmp_path, {"context_dev_api_key": _KEY, "tavily_api_key": _KEY})
    result = await _invoke(WebTool(config))
    assert result["success"] == 0
    assert [call["path"] for call in search_service.calls] == ["/tavily"]


@pytest.mark.parametrize(
    "password,expected_uri,receiver_env",
    [
        (
            "${DB_PASSWORD:-synthetic-p@ss}",
            "postgresql://user:${DB_PASSWORD}@db.example/warehouse",
            {"DB_PASSWORD": "synthetic-p@ss"},
        ),
        (
            "prefix-${DB_PASSWORD:-synthetic-p@ss}",
            "postgresql://user:${DATUS_DS_PG_URI_PASSWORD}@db.example/warehouse",
            {"DATUS_DS_PG_URI_PASSWORD": "prefix-synthetic-p@ss"},
        ),
        ("${OPTIONAL_PASSWORD:-}", "postgresql://user:${OPTIONAL_PASSWORD:-}@db.example/warehouse", {}),
    ],
)
def test_native_project_export_removes_whole_uri_password_default(
    tmp_path, monkeypatch, password, expected_uri, receiver_env
):
    monkeypatch.delenv("OPTIONAL_PASSWORD", raising=False)
    monkeypatch.delenv("DB_PASSWORD", raising=False)
    project = tmp_path / "project"
    config = project / "conf" / "agent.yml"
    config.parent.mkdir(parents=True)
    services = {
        "datasources": {
            "pg": {
                "type": "postgres",
                "uri": f"postgresql://user:{password}@db.example/warehouse",
                "port": "${DB_PORT:-5432}",
            }
        }
    }
    original = yaml.safe_dump(
        {"agent": {"home": str(tmp_path / "home"), "project_name": "uri_password", "services": services}}
    ).encode()
    config.write_bytes(original)
    before, _ = _load_web_config(tmp_path / "before", {}, services=services)
    process = subprocess.run(
        [sys.executable, "-c", "from datus.entrypoints import cli_main; cli_main()", "package", "-y"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    with zipfile.ZipFile(project / "uri_password.zip") as archive:
        exported = yaml.safe_load(archive.read("conf/agent.yml"))["agent"]
    assert exported["services"]["datasources"]["pg"]["uri"] == expected_uri
    assert exported["services"]["datasources"]["pg"]["port"] == "${DB_PORT:-5432}"
    for variable, value in receiver_env.items():
        monkeypatch.setenv(variable, value)
    after, _ = _load_web_config(tmp_path / "received", {}, services=exported["services"])
    assert before.services.datasources["pg"].uri == after.services.datasources["pg"].uri
    assert config.read_bytes() == original


def test_native_project_export_keeps_empty_model_secret_default_disabled(search_service, tmp_path, monkeypatch):
    monkeypatch.delenv("OPTIONAL_MODEL", raising=False)
    project = tmp_path / "project"
    config = project / "conf" / "agent.yml"
    config.parent.mkdir(parents=True)
    models = {"optional": {"type": "openai", "model": "gpt-4.1", "api_key": "${OPTIONAL_MODEL:-}"}}
    original = yaml.safe_dump(
        {"agent": {"home": str(tmp_path / "home"), "project_name": "empty_model", "models": models}}
    ).encode()
    config.write_bytes(original)
    before, _ = _load_web_config(tmp_path / "before", {}, models=models)
    process = subprocess.run(
        [sys.executable, "-c", "from datus.entrypoints import cli_main; cli_main()", "package", "-y"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    with zipfile.ZipFile(project / "empty_model.zip") as archive:
        exported = yaml.safe_load(archive.read("conf/agent.yml"))["agent"]
    after, _ = _load_web_config(tmp_path / "received", {}, models=exported["models"])
    assert before.model_config("optional").api_key == after.model_config("optional").api_key == ""
    assert config.read_bytes() == original
    assert search_service.calls == []


@pytest.mark.parametrize(
    "document,services",
    [
        ({"context_dev_api_key": 728193950671}, {}),
        ({"context_dev_api_key": True}, {}),
        ({"context_dev_api_key": [_KEY]}, {}),
        ({"tavily_api_key": 728193950671}, {}),
        ({}, {"mcp_servers": {"lookup": {"headers": {"Authorization": 728193950671}}}}),
        ({}, {"mcp_servers": {"lookup": {"headers": {"authorization": False}}}}),
        (
            {},
            {"datasources": {"pg": {"type": "postgres", "host": "db.example", "port": 5432, "password": True}}},
        ),
    ],
)
def test_native_project_export_rejects_unsupported_secret_values(search_service, tmp_path, document, services):
    project = tmp_path / "project"
    config = project / "conf" / "agent.yml"
    config.parent.mkdir(parents=True)
    original = yaml.safe_dump(
        {
            "agent": {
                "home": str(tmp_path / "home"),
                "project_name": "numeric_secret",
                "document": document,
                "services": services,
            }
        }
    ).encode()
    config.write_bytes(original)
    process = subprocess.run(
        [sys.executable, "-c", "from datus.entrypoints import cli_main; cli_main()", "package", "-y"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert process.returncode == 1
    assert "secret scan failed" in process.stdout + process.stderr
    assert _KEY not in process.stdout + process.stderr
    assert repr(_KEY) not in process.stdout + process.stderr
    assert "728193950671" not in process.stdout + process.stderr
    assert not (project / "numeric_secret.zip").exists()
    assert config.read_bytes() == original
    assert search_service.calls == []


@pytest.mark.parametrize("password", [728193950671, -728193950.625, 0, 0.0])
def test_native_export_rebinds_numeric_datasource_password(search_service, tmp_path, monkeypatch, password):
    project = tmp_path / "project"
    config = project / "conf" / "agent.yml"
    config.parent.mkdir(parents=True)
    services = {"datasources": {"pg": {"type": "postgres", "host": "db.example", "port": 5432, "password": password}}}
    if not password:
        services["datasources"]["pg"]["uri"] = "postgresql://db.example/warehouse"
    document = {"context_dev_api_key": "${DATUS_DS_PG_PASSWORD}"}
    monkeypatch.setenv("DATUS_DS_PG_PASSWORD", _KEY)
    before, _ = _load_web_config(tmp_path / "before", document, services=services)
    assert before.services.datasources["pg"].password == (str(password) if password else password)
    agent = {"home": str(tmp_path / "home"), "project_name": "numeric_db", "services": services, "document": document}
    original = yaml.safe_dump({"agent": agent}).encode()
    config.write_bytes(original)
    process = subprocess.run(
        [sys.executable, "-c", "from datus.entrypoints import cli_main; cli_main()", "package", "-y"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    # A single zero occurs in unrelated CLI output and archive metadata.
    plaintext = str(password) if password else f"password: {password}"
    assert plaintext not in process.stdout + process.stderr
    assert process.returncode == 0, process.stdout + process.stderr
    with zipfile.ZipFile(project / "numeric_db.zip") as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    assert all(plaintext.encode() not in content for content in entries.values())
    exported = yaml.safe_load(entries["conf/agent.yml"])["agent"]
    bindings = json.loads(entries["package_manifest.json"])["env_vars"]
    assert exported["services"]["datasources"]["pg"]["password"] == "${DATUS_DS_PG_PASSWORD_2}"
    assert {row["var"] for row in bindings} == {"DATUS_DS_PG_PASSWORD", "DATUS_DS_PG_PASSWORD_2"}
    monkeypatch.setenv("DATUS_DS_PG_PASSWORD_2", str(password))
    after, _ = _load_web_config(tmp_path / "received", exported["document"], services=exported["services"])
    assert after.services.datasources["pg"].password == str(password)
    assert after.services.datasources["pg"].uri == before.services.datasources["pg"].uri
    assert after.context_dev_api_key == _KEY
    assert config.read_bytes() == original
    assert search_service.calls == []


@pytest.mark.parametrize("value", [None, "", "   "])
def test_native_export_preserves_disabled_values_and_numeric_ports(search_service, tmp_path, monkeypatch, value):
    project = tmp_path / "project"
    config = project / "conf" / "agent.yml"
    config.parent.mkdir(parents=True)
    document = {"context_dev_api_key": value, "tavily_api_key": None}
    models = {"primary": {"type": "openai", "model": "synthetic-model", "api_key": "${TAVILY_API_KEY:-" + _KEY + "}"}}
    services = {"datasources": {"pg": {"type": "postgres", "host": "db.example", "port": 5432, "password": value}}}
    before, _ = _load_web_config(tmp_path / "before", document, models=models, services=services)
    original = yaml.safe_dump(
        {
            "agent": {
                "home": str(tmp_path / "home"),
                "project_name": "disabled_secret",
                "document": document,
                "models": models,
                "services": services,
            }
        }
    ).encode()
    config.write_bytes(original)
    process = subprocess.run(
        [sys.executable, "-c", "from datus.entrypoints import cli_main; cli_main()", "package", "-y"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    with zipfile.ZipFile(project / "disabled_secret.zip") as archive:
        exported = yaml.safe_load(archive.read("conf/agent.yml"))["agent"]
        bindings = json.loads(archive.read("package_manifest.json"))["env_vars"]
    assert [row["config_paths"] for row in bindings if row["var"] == "TAVILY_API_KEY"] == [["models.primary.api_key"]]
    monkeypatch.setenv("TAVILY_API_KEY", _KEY)
    after, _ = _load_web_config(
        tmp_path / "received", exported["document"], models=exported["models"], services=exported["services"]
    )
    assert before.model_config("primary").api_key == after.model_config("primary").api_key == _KEY
    assert before.tavily_api_key is after.tavily_api_key is None
    assert before.context_dev_api_key is after.context_dev_api_key is None
    assert before.services.datasources["pg"].password == after.services.datasources["pg"].password == value
    assert exported["services"]["datasources"]["pg"]["port"] == 5432
    assert before.services.datasources["pg"].port == after.services.datasources["pg"].port
    assert config.read_bytes() == original
    assert search_service.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["context_dev_api_key", "tavily_api_key"])
async def test_native_auth_cache_refreshes_search_credentials(search_service, tmp_path, provider):
    """Hot configuration changes reach the native tool through the official service dependency."""
    import httpx
    from fastapi import FastAPI

    from datus.api import deps
    from datus.api.auth import AppContext, HeaderContextProvider
    from datus.api.deps import ServiceDep
    from datus.api.services.datus_service_cache import DatusServiceCache

    key_a, key_b = _KEY, _KEY + "-rotated"
    choices = {"initial": key_a, "rotate": key_b, "disable": None, "enable": key_b, "same": key_b}
    configs = {
        revision: AgentConfig(
            nodes={},
            home=str(tmp_path),
            project_root=str(tmp_path),
            skip_init_dirs=True,
            document={"context_dev_api_key": None, "tavily_api_key": None, provider: key},
        )
        for revision, key in choices.items()
    }

    class Snapshots(HeaderContextProvider):
        async def authenticate(self, request):
            return AppContext(project_id="web-search-project", config=configs[request.headers["X-Test-Revision"]])

    app = FastAPI()
    cache = DatusServiceCache(max_size=1)

    @app.post("/native-host/search")
    async def search(svc: ServiceDep):
        tools = {tool.name: tool for tool in WebTool(svc.agent_config).available_tools()}
        result = None
        if "web_search" in tools:
            result = await tools["web_search"].on_invoke_tool(
                None, json.dumps({"keywords": ["SQLite SELECT syntax"], "max_results": 1})
            )
        return {
            "search_exposed": "web_search" in tools,
            "success": result["success"] if result else None,
            "facade": id(svc),
            "task_manager": id(svc.task_manager),
        }

    names = (
        "_auth_provider",
        "_service_cache",
        "_datasource",
        "_default_source",
        "_default_interactive",
        "_stream_thinking",
        "_task_manager_factory",
    )
    previous = {name: getattr(deps, name) for name in names}
    rows = []
    try:
        deps.init_deps(Snapshots(), cache)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://native-host") as client:
            for revision, key in choices.items():
                search_service.expected_key = key or "synthetic-disabled-recipient"
                before = len(search_service.calls)
                response = await client.post("/native-host/search", headers={"X-Test-Revision": revision})
                assert response.status_code == 200
                body = response.json()
                calls = search_service.calls[before:]
                rows.append({**body, "calls": len(calls), "authorized": calls[-1]["authorized"] if calls else None})
    finally:
        for name, value in previous.items():
            setattr(deps, name, value)
        await cache.shutdown()

    assert [row["search_exposed"] for row in rows] == [True, True, False, True, True]
    assert [row["calls"] for row in rows] == [1, 1, 0, 1, 1]
    assert [row["authorized"] for row in rows] == [True, True, None, True, True]
    assert [row["success"] for row in rows] == [1, 1, None, 1, 1]
    assert rows[-1]["facade"] == rows[-2]["facade"]
    assert len({row["task_manager"] for row in rows}) == 1


@pytest.mark.asyncio
async def test_blank_tavily_environment_selects_explicit_context(search_service, tmp_path, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", " \t ")
    config, _ = _load_web_config(tmp_path, {"context_dev_api_key": _KEY})
    result = await _invoke(WebTool(config))
    assert result["success"] == 1
    assert [call["path"] for call in search_service.calls] == ["/context"]
    assert search_service.calls[0]["authorized"] is True


@pytest.mark.parametrize(
    "sections,expected_ttls",
    [
        ({"compact": {"major": {"token_threshold": 0.9}}}, []),
        ({"compact": {"minor": {"mid_turn_token_threshold": 0.75}}}, []),
        ({"services": {"datasources": {"snow": {"type": "snowflake", "secret_cache_ttl_seconds": 300}}}}, [300]),
        ({"compact": {"major": {"token_threshold": "0.9"}, "minor": {"mid_turn_token_threshold": "0.75"}}}, []),
    ],
)
def test_native_export_preserves_noncredential_token_and_secret_settings(
    search_service, tmp_path, sections, expected_ttls
):
    project = tmp_path / "project"
    config = project / "conf" / "agent.yml"
    config.parent.mkdir(parents=True)
    original = yaml.safe_dump(
        {"agent": {"home": str(tmp_path / "home"), "project_name": "numeric_settings", **sections}}
    ).encode()
    config.write_bytes(original)
    process = subprocess.run(
        [sys.executable, "-c", "from datus.entrypoints import cli_main; cli_main()", "package", "-y"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    with zipfile.ZipFile(project / "numeric_settings.zip") as archive:
        exported = yaml.safe_load(archive.read("conf/agent.yml"))["agent"]
        bindings = json.loads(archive.read("package_manifest.json"))["env_vars"]
    assert {name: exported[name] for name in sections} == sections
    assert bindings == []
    received, _ = _load_web_config(tmp_path / "received", {}, **sections)
    assert received.compact.major.token_threshold == 0.9
    assert received.compact.minor.mid_turn_token_threshold == 0.75
    assert [
        source.extra["secret_cache_ttl_seconds"] for source in received.services.datasources.values()
    ] == expected_ttls
    assert config.read_bytes() == original
    assert search_service.calls == []


@pytest.mark.parametrize("location", ["password", "uri", "extra", "context_dev_api_key", "tavily_api_key", "mcp"])
@pytest.mark.parametrize(
    "first,second",
    [
        (_KEY + "-first", _KEY + "-second"),
        (_KEY + "-first", ""),
        ("", _KEY + "-second"),
        (_KEY + "-first", None),
        (None, _KEY + "-second"),
    ],
    ids=["distinct", "disabled-second", "disabled-first", "bare-second", "bare-first"],
)
def test_native_export_rejects_conflicting_credential_defaults(search_service, tmp_path, location, first, second):
    left = "${SHARED_DEFAULT}" if first is None else "${SHARED_DEFAULT:-" + first + "}"
    right = "${SHARED_DEFAULT}" if second is None else "${SHARED_DEFAULT:-" + second + "}"
    mcp = None
    if location in ("password", "uri"):
        datasources = {}
        for name, value in (("alpha", left), ("beta", right)):
            credential = value if location == "password" else f"postgresql://user:{value}@db.example/{name}"
            datasources[name] = {"type": "postgres", location: credential}
        sections = {"services": {"datasources": datasources}}
    elif location == "extra":
        extra = {"tls.password": left, "tls": {"password": right}}
        sections = {"services": {"datasources": {"pg": {"type": "postgres", "extra": extra}}}}
    elif location == "mcp":
        sections = {"document": {"context_dev_api_key": left}}
        mcp = {"mcpServers": {"lookup": {"url": "https://mcp.example", "headers": {"Authorization": right}}}}
    else:
        sections = {
            "models": {"primary": {"type": "openai", "model": "synthetic-model", "api_key": left}},
            "document": {location: right},
        }
    _assert_export_rejects_credential_conflict(tmp_path, sections, mcp)
    assert search_service.calls == []


def test_native_export_rejects_shared_model_key_and_uri_port(search_service, tmp_path):
    model = {"type": "openai", "model": "synthetic-model", "api_key": "${SHARED_DEFAULT:-" + _KEY + "-first}"}
    source = {"type": "postgres", "uri": "postgresql://db.example:${SHARED_DEFAULT:-5432}/warehouse"}
    sections = {"models": {"primary": model}, "services": {"datasources": {"pg": source}}}
    _assert_export_rejects_credential_conflict(tmp_path, sections, None)
    assert search_service.calls == []


@pytest.mark.parametrize("credential", ["context", "mcp"])
@pytest.mark.parametrize("default", ["public", ""])
def test_native_export_rejects_bare_key_shared_with_setting(search_service, tmp_path, credential, default):
    source = {"type": "postgres", "uri": "postgresql://${SHARED_DEFAULT:-" + default + "}/warehouse"}
    sections = {"services": {"datasources": {"pg": source}}}
    mcp = None
    if credential == "context":
        sections["document"] = {"context_dev_api_key": "${SHARED_DEFAULT}"}
    else:
        mcp = {"mcpServers": {"lookup": {"headers": {"Authorization": "${SHARED_DEFAULT}"}}}}
    _assert_export_rejects_credential_conflict(tmp_path, sections, mcp)
    assert search_service.calls == []


def test_native_export_rejects_implicit_tavily_collision(search_service, tmp_path):
    model = {"type": "openai", "model": "synthetic-model", "api_key": "${TAVILY_API_KEY:-" + _KEY + "-first}"}
    _assert_export_rejects_credential_conflict(tmp_path, {"models": {"primary": model}}, None)
    assert search_service.calls == []


def _assert_export_rejects_credential_conflict(tmp_path, sections, mcp):
    project = tmp_path / "project"
    config = project / "conf" / "agent.yml"
    config.parent.mkdir(parents=True)
    home = tmp_path / "home"
    original = yaml.safe_dump(
        {"agent": {"home": str(home), "project_name": "conflicting_defaults", **sections}}
    ).encode()
    config.write_bytes(original)
    sources = {config: original}
    if mcp is not None:
        mcp_config = home / "conf" / ".mcp.json"
        mcp_config.parent.mkdir(parents=True)
        sources[mcp_config] = json.dumps(mcp).encode()
        mcp_config.write_bytes(sources[mcp_config])
    process = subprocess.run(
        [sys.executable, "-c", "from datus.entrypoints import cli_main; cli_main()", "package", "-y"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    output = process.stdout + process.stderr
    assert process.returncode == 1
    assert "conflicting credential defaults" in output.lower()
    assert "distinct environment variable names" in output.lower()
    assert all(
        variant not in output
        for secret in (_KEY + "-first", _KEY + "-second")
        for variant in (secret, repr(secret), json.dumps(secret))
    )
    assert not (project / "conflicting_defaults.zip").exists()
    assert all(path.read_bytes() == value for path, value in sources.items())


@pytest.mark.parametrize(
    "value,initial_env,receiver_env",
    [
        ("${SHARED_DEFAULT:-" + _KEY + "}", None, _KEY),
        ("${SHARED_DEFAULT}", _KEY, _KEY),
        ("${SHARED_DEFAULT:-}", None, None),
    ],
)
def test_native_export_retains_compatible_shared_credential_references(
    search_service, tmp_path, monkeypatch, value, initial_env, receiver_env
):
    monkeypatch.delenv("SHARED_DEFAULT", raising=False)
    monkeypatch.delenv("NONSECRET_SETTING", raising=False)
    if initial_env is not None:
        monkeypatch.setenv("SHARED_DEFAULT", initial_env)
    models = {"primary": {"type": "openai", "model": "synthetic-model", "api_key": value}}
    document = {"context_dev_api_key": value}
    services = {
        "datasources": {
            "pg": {"type": "postgres", "host": "${NONSECRET_SETTING:-db.example}", "port": "${NONSECRET_SETTING:-5432}"}
        }
    }
    before, _ = _load_web_config(tmp_path / "before", document, models=models, services=services)
    project = tmp_path / "project"
    config = project / "conf" / "agent.yml"
    config.parent.mkdir(parents=True)
    original = yaml.safe_dump(
        {
            "agent": {
                "home": str(tmp_path / "home"),
                "project_name": "compatible_defaults",
                "models": models,
                "document": document,
                "services": services,
            }
        }
    ).encode()
    config.write_bytes(original)
    process = subprocess.run(
        [sys.executable, "-c", "from datus.entrypoints import cli_main; cli_main()", "package", "-y"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    with zipfile.ZipFile(project / "compatible_defaults.zip") as archive:
        entries = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
    agent = yaml.safe_load(entries["conf/agent.yml"])["agent"]
    bindings = {row["var"]: row for row in json.loads(entries["package_manifest.json"])["env_vars"]}
    monkeypatch.delenv("SHARED_DEFAULT", raising=False)
    if receiver_env is not None:
        monkeypatch.setenv("SHARED_DEFAULT", receiver_env)
    after, _ = _load_web_config(
        tmp_path / "received", agent["document"], models=agent["models"], services=agent["services"]
    )
    assert after.model_config("primary").api_key == before.model_config("primary").api_key
    assert after.context_dev_api_key == before.context_dev_api_key
    assert agent["services"] == services
    assert set(bindings["SHARED_DEFAULT"]["config_paths"]) == {"models.primary.api_key", "document.context_dev_api_key"}
    assert all(_KEY.encode() not in content for content in entries.values())
    assert config.read_bytes() == original
    assert search_service.calls == []
