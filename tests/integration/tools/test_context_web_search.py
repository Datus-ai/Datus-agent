# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.
"""Exercise the registered web-search tool against a real local HTTP service."""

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
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("CONTEXT_DEV_API_KEY", raising=False)
    state = SimpleNamespace(
        mode="ok",
        payload={"results": [{**_ROW, "highlights": ["SELECT syntax"]}]},
        calls=[],
        wire=[],
        disconnections=[],
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            state.calls.append({"path": self.path})
            self.send_response(200)
            self.end_headers()

        def do_POST(self) -> None:
            state.calls.append(
                {
                    "path": self.path,
                    "body": json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                    "authorized": self.headers.get("Authorization") == "Bearer " + _KEY,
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
    result = await _invoke(_web(tmp_path, document={}), max_results=1)
    assert result["success"] == 1, result
    assert search_service.calls[0]["body"]["limit"] == 1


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
    [(_KEY, "CONTEXT_DEV_API_KEY", False), ("${CUSTOM_CONTEXT_SEARCH_KEY}", "CUSTOM_CONTEXT_SEARCH_KEY", True)],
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
