"""
Integration tests for Chat API endpoints with real LLM interaction.

Exercises the full streaming chat lifecycle against the california_schools
SQLite database with a real LLM backend. Each test targets a distinct
user-facing scenario; prompts are designed to be short and deterministic
so that total LLM round-trips stay minimal.

  Basic stream      — SSE lifecycle (message/session/end), session list, history, delete
  Resume            — start via task_manager, reconnect via /resume
  Multi-turn        — two turns on the same session, context preserved
  Subagent routing  — route to chatbot custom sub-agent
  Stop mid-stream   — interrupt a running task via /stop
  Source proxy       — source="web" proxies fs tools, tool_result resolves channel
  ask_user e2e      — LLM calls ask_user, frontend submits via /user_interaction
  Invalid subagent  — 404 for non-existent subagent
  Error paths       — stop/resume/interaction on non-existent sessions
"""

import argparse
import asyncio
import csv
import json
import secrets
import shutil
import sqlite3
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

TESTS_ROOT = Path(__file__).resolve().parent.parent.parent
CONF_DIR = TESTS_ROOT / "conf"


# ---------------------------------------------------------------------------
# SSE helpers
# ---------------------------------------------------------------------------


def parse_sse_body(body: str) -> list[dict]:
    """Parse raw SSE text into a list of {id, event, data} dicts."""
    events, current = [], {}
    for line in body.split("\n"):
        if line.startswith("id: "):
            current["id"] = int(line[4:])
        elif line.startswith("event: "):
            current["event"] = line[7:]
        elif line.startswith("data: "):
            try:
                current["data"] = json.loads(line[6:])
            except json.JSONDecodeError:
                current["data"] = line[6:]
        elif line == "" and current:
            events.append(current)
            current = {}
    if current:
        events.append(current)
    return events


def find_events(events: list[dict], event_type: str) -> list[dict]:
    return [e for e in events if e.get("event") == event_type]


def find_event(events: list[dict], event_type: str) -> Optional[dict]:
    matches = find_events(events, event_type)
    return matches[0] if matches else None


def unique_session_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _svc_mod():
    return sys.modules["datus.api.service"]


@pytest.fixture(scope="module")
def chat_agent_config(tmp_path_factory):
    """Load AgentConfig with bird_school datasource."""
    src = CONF_DIR / "agent.yml"
    tmp_cfg = tmp_path_factory.mktemp("chat_api_conf") / "agent.yml"
    shutil.copy2(src, tmp_cfg)
    from datus.configuration.agent_config_loader import load_agent_config

    return load_agent_config(config=str(tmp_cfg), datasource="bird_school", reload=True, force=True, yes=True)


@pytest.fixture(scope="module")
def chat_datus_service(chat_agent_config):
    from datus.api.services.datus_service import DatusService

    return DatusService(agent_config=chat_agent_config, project_id="chat_integration_test")


@asynccontextmanager
async def chat_http_client(
    chat_agent_config,
    chat_datus_service,
    *,
    config_path="tests/conf/agent.yml",
    service_cache=None,
    auth_provider=None,
    task_manager_factory=None,
):
    """AsyncClient wired to the full FastAPI app with real DatusService."""
    import datus.api.deps as deps_mod
    from datus.api.auth import HeaderContextProvider
    from datus.api.deps import init_deps
    from datus.api.service import DatusAPIService, create_app
    from datus.api.services.datus_service_cache import DatusServiceCache

    agent_args = argparse.Namespace(
        datasource=chat_agent_config.current_datasource or "bird_school",
        config=config_path,
        max_steps=20,
        workflow="fixed",
        load_cp=None,
        debug=False,
    )
    app = create_app(agent_args)
    app.state.api_token = secrets.token_urlsafe(32)

    mod = _svc_mod()
    saved = mod.service
    saved_deps = (
        deps_mod._auth_provider,
        deps_mod._service_cache,
        deps_mod._datasource,
        deps_mod._default_source,
        deps_mod._default_interactive,
        deps_mod._stream_thinking,
        deps_mod._task_manager_factory,
    )
    cache = service_cache if service_cache is not None else DatusServiceCache(max_size=4)

    async def _factory():
        return chat_datus_service

    # Enter try/finally BEFORE mutating globals so failures during setup
    # (DatusAPIService, init_deps, cache.get_or_create) still unwind the
    # patched module state and shut the cache down cleanly.
    try:
        mod.service = DatusAPIService(agent_args)
        init_deps(
            auth_provider or HeaderContextProvider(),
            cache,
            datasource=chat_agent_config.current_datasource or "bird_school",
            task_manager_factory=task_manager_factory,
        )
        await cache.get_or_create("default", _factory)

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://127.0.0.1",
            headers={"X-Datus-API-Token": app.state.api_token},
            timeout=120.0,
        ) as c:
            yield c
    finally:
        mod.service = saved
        (
            deps_mod._auth_provider,
            deps_mod._service_cache,
            deps_mod._datasource,
            deps_mod._default_source,
            deps_mod._default_interactive,
            deps_mod._stream_thinking,
            deps_mod._task_manager_factory,
        ) = saved_deps
        # Shut the cache down last so if it raises the globals are already restored.
        await cache.shutdown()


@pytest_asyncio.fixture(scope="module")
async def chat_client(chat_agent_config, chat_datus_service):
    async with chat_http_client(chat_agent_config, chat_datus_service) as client:
        yield client


# ---------------------------------------------------------------------------
# Helper to start a task via task_manager and wait for node init
# ---------------------------------------------------------------------------


async def _start_task(svc, message, session_id, *, source=None):
    """Start a background chat task and wait for node creation."""
    from datus.api.models.cli_models import StreamChatInput

    req = StreamChatInput(message=message, session_id=session_id)
    if source:
        req.source = source
    task = await svc.task_manager.start_chat(svc.agent_config, req)
    for _ in range(120):
        await asyncio.sleep(0.5)
        if task.node is not None or task.status != "running":
            break
    return task


async def _cleanup_task(svc, task):
    """Stop and cancel a task, swallowing errors."""
    await svc.task_manager.stop_task(task.session_id)
    if task.asyncio_task and not task.asyncio_task.done():
        task.asyncio_task.cancel()
        try:
            await asyncio.wait_for(task.asyncio_task, timeout=10)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            pass


# ---------------------------------------------------------------------------
# Tests — N9 series
# ---------------------------------------------------------------------------


@pytest.mark.nightly
@pytest.mark.product_e2e
class TestAPIChatN9:
    """N9: Chat API integration tests with real LLM."""

    # ------ Basic stream + session lifecycle ------

    @pytest.mark.asyncio
    async def test_stream_and_session_lifecycle(self, chat_client):
        """stream → verify SSE events → list sessions → history → delete."""
        question = "Please run the following SQL: SELECT COUNT(*) FROM schools;"
        resp = await chat_client.post("/api/v1/chat/stream", json={"message": question})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")

        events = parse_sse_body(resp.text)
        assert len(events) >= 3

        [session_ev] = find_events(events, "session")
        sid = session_ev["data"]["session_id"]

        [end_ev] = find_events(events, "end")
        assert end_ev["data"]["session_id"] == sid
        assert end_ev["data"]["action_count"] > 0

        page = (await chat_client.get("/api/v1/chat/history/page", params={"session_id": sid})).json()
        assert page["data"]["last_call_input_tokens"] == end_ev["data"]["session_total_tokens"] > 0
        assert page["data"]["context_length"] == end_ev["data"]["context_length"]

        # A generated name is optional, but must be durable before it is announced.
        body = (await chat_client.get("/api/v1/chat/sessions")).json()
        row = next(s for s in body["data"]["sessions"] if s["session_id"] == sid)
        assert row["user_query"] == question
        name = row.get("display_name")
        assert name is None or (name.strip() and len(name) <= 64 and len(name.splitlines()) == 1)
        for title in find_events(events, "title"):
            assert title["data"] == {"session_id": sid, "title": row["display_name"]}
            assert session_ev["id"] < title["id"] < end_ev["id"]

        # history
        body = (await chat_client.get("/api/v1/chat/history", params={"session_id": sid})).json()
        assert body["success"] is True
        roles = [m["role"] for m in body["data"].get("messages", [])]
        assert "user" in roles and "assistant" in roles

        # delete — API returns success; session file may already be cleaned
        # by the node itself, so we only assert the API call succeeds.
        del_body = (await chat_client.delete(f"/api/v1/chat/sessions/{sid}")).json()
        assert del_body["success"] is True

    @pytest.mark.asyncio
    async def test_session_rename_keeps_original_question_and_history(self, chat_client):
        question = "How many schools are there in total?"
        response = await chat_client.post("/api/v1/chat/stream", json={"message": question})
        [session] = find_events(parse_sse_body(response.text), "session")
        sid = session["data"]["session_id"]
        path = f"/api/v1/chat/sessions/{sid}"
        try:
            params = {"session_id": sid}
            history_path = "/api/v1/chat/history"
            original = (await chat_client.get(history_path, params=params)).json()["data"]["messages"]
            assert {"user", "assistant"} <= {message["role"] for message in original}
            # Non-windowed history regenerates replay IDs. Identify them before any write.
            replay = (await chat_client.get(history_path, params=params)).json()["data"]["messages"]

            renamed = await chat_client.put(path, json={"display_name": " School counts "})
            assert renamed.json()["data"] == {"display_name": "School counts"}

            sessions = (await chat_client.get("/api/v1/chat/sessions")).json()["data"]["sessions"]
            item = next(row for row in sessions if row["session_id"] == sid)
            assert item["display_name"] == "School counts"
            assert item["user_query"] == question

            history = (await chat_client.get(history_path, params=params)).json()["data"]
            assert history["display_name"] == "School counts"
            for before, repeated, after in zip(original, replay, history["messages"], strict=True):
                if before["message_id"] != repeated["message_id"] and all(
                    uuid.UUID(msg["message_id"]).version == 4 for msg in (before, repeated, after)
                ):
                    after = {**after, "message_id": before["message_id"]}
                assert after == before
        finally:
            await chat_client.delete(path)

    # ------ Resume (reconnect) ------

    @pytest.mark.asyncio
    async def test_resume_from_cursor(self, chat_client, chat_datus_service):
        """start task → wait for events → resume from cursor 0."""
        session_id = unique_session_id("resume_sess")
        task = await _start_task(chat_datus_service, "How many charter schools are there?", session_id)
        try:
            resp = await chat_client.post(
                "/api/v1/chat/resume",
                json={"session_id": task.session_id, "from_event_id": 0},
            )
            assert resp.status_code == 200
            if "text/event-stream" in resp.headers.get("content-type", ""):
                events = parse_sse_body(resp.text)
                assert len(events) >= 1
                ids = [e["id"] for e in events if e.get("id", -1) >= 0]
                # Resume must replay numbered events as a contiguous sequence
                # starting at id=0. Empty list matches list(range(0)) == [],
                # so the check is unconditional — no hidden skip branch.
                assert ids == list(range(len(ids))), f"resume events must be a contiguous 0..N sequence, got {ids}"
            else:
                assert resp.json().get("errorCode") == "TASK_NOT_FOUND"
        finally:
            await _cleanup_task(chat_datus_service, task)

    # ------ Multi-turn context ------

    @pytest.mark.asyncio
    async def test_multi_turn_context(self, chat_client):
        """two turns on the same session, second references first."""
        r1 = await chat_client.post("/api/v1/chat/stream", json={"message": "What columns does the frpm table have?"})
        events1 = parse_sse_body(r1.text)
        sid = find_event(events1, "session")["data"]["session_id"]
        [end] = find_events(events1, "end")
        assert end["data"]["session_id"] == sid
        assert end["data"]["action_count"] > 0

        r2 = await chat_client.post(
            "/api/v1/chat/stream",
            json={"message": "Which of those columns stores the county name?", "session_id": sid},
        )
        events2 = parse_sse_body(r2.text)
        assert not find_events(events2, "title")
        [end] = find_events(events2, "end")
        assert end["data"]["session_id"] == sid
        assert end["data"]["action_count"] > 0
        assert "county" in json.dumps([e.get("data", {}) for e in events2]).lower()

        # history has both turns
        body = (await chat_client.get("/api/v1/chat/history", params={"session_id": sid})).json()
        assert len([m for m in body["data"].get("messages", []) if m["role"] == "user"]) >= 2
        await chat_client.delete(f"/api/v1/chat/sessions/{sid}")

    # ------ Subagent routing (chatbot) ------

    @pytest.mark.asyncio
    async def test_chatbot_subagent(self, chat_client):
        """route to chatbot custom sub-agent, verify completion."""
        resp = await chat_client.post(
            "/api/v1/chat/stream",
            json={"message": "How many rows are in the schools table?", "subagent_id": "chatbot"},
        )
        assert resp.status_code == 200
        events = parse_sse_body(resp.text)
        [session_ev] = find_events(events, "session")
        [end] = find_events(events, "end")
        assert end["data"]["session_id"] == session_ev["data"]["session_id"]
        assert end["data"]["action_count"] > 0
        await chat_client.delete(f"/api/v1/chat/sessions/{session_ev['data']['session_id']}")

    # ------ Stop mid-stream ------

    @pytest.mark.asyncio
    async def test_stop_running_chat(self, chat_client, chat_datus_service):
        """start a chat, stop it, verify task terminates."""
        session_id = unique_session_id("stop_sess")
        task = await _start_task(
            chat_datus_service,
            "List all distinct counties, their school counts, and average enrollment",
            session_id,
        )
        try:
            # If the task is still running when we arrive, send /stop and wait
            # for it to terminate. If it already finished on its own (fast
            # LLM / small workload), we skip the stop call — the terminal-
            # state assert below still fires, so the test never silently passes.
            stop_success: bool | None = None
            if task.status == "running":
                body = (await chat_client.post("/api/v1/chat/stop", json={"session_id": session_id})).json()
                stop_success = body["success"]
                for _ in range(20):
                    await asyncio.sleep(0.5)
                    if task.status != "running":
                        break
            # Unconditional terminal-state check — applies whether we stopped
            # the task or it finished on its own.
            assert task.status in ("cancelled", "completed", "error"), (
                f"task should reach a terminal state, got {task.status}"
            )
            # Only assert stop-endpoint success if we actually called it.
            assert stop_success in (None, True), f"chat/stop must report success when invoked, got {stop_success}"
        finally:
            await _cleanup_task(chat_datus_service, task)

    # ------ Source proxy + tool_result ------

    @pytest.mark.asyncio
    async def test_source_proxy_tool_result(self, chat_client, chat_datus_service, tmp_path):
        """source='vscode' proxies fs tools; execute via FilesystemFuncTool, submit result via REST."""
        from datus.tools.func_tool.filesystem_tools import FilesystemFuncTool

        fs_tool = FilesystemFuncTool(root_path=str(tmp_path))
        session_id = unique_session_id("proxy_sess")
        target_relpath = "test_output_dir/placeholder.txt"

        task = await _start_task(
            chat_datus_service,
            "Do not ask any follow-up question. Use the filesystem write_file tool exactly once "
            f"to create {target_relpath} with content 'nightly-ok'.",
            session_id,
            source="vscode",
        )
        try:
            if task.node is None:
                pytest.fail(f"Node not created in time for session {session_id}; status={task.status}")

            # Respond as proxied tool calls arrive on the SSE stream
            responded_ids = set()
            async with asyncio.timeout(120):
                async for ev in chat_datus_service.task_manager.consume_events(task, start_from=0):
                    if ev.event != "message" or not hasattr(ev.data, "payload"):
                        continue
                    p = ev.data.payload
                    if not p or not p.content:
                        continue
                    for c in p.content:
                        if c.type != "call-tool" or not c.payload.get("proxied"):
                            continue
                        call_tool_id = c.payload.get("callToolId")
                        if not call_tool_id or call_tool_id in responded_ids:
                            continue
                        responded_ids.add(call_tool_id)

                        tool_name = c.payload.get("toolName", "")
                        tool_params = c.payload.get("toolParams", {})

                        # Execute the tool locally via FilesystemFuncTool
                        handler = getattr(fs_tool, tool_name, None)
                        if handler is None:
                            pytest.fail(
                                f"Unexpected proxied tool call: {tool_name!r} params={tool_params!r}; "
                                "expected a filesystem tool exposed by FilesystemFuncTool"
                            )
                        result = handler(**tool_params)
                        tool_result = result.model_dump()

                        # Submit result via REST API
                        resp = await chat_client.post(
                            "/api/v1/chat/tool_result",
                            json={
                                "session_id": session_id,
                                "call_tool_id": call_tool_id,
                                "tool_result": tool_result,
                            },
                        )
                        assert resp.json()["success"] is True

            assert len(responded_ids) >= 1, "Expected at least one proxied tool call"
            assert task.status == "completed", f"source proxy task should complete after tool result, got {task.status}"
            assert (tmp_path / target_relpath).read_text(encoding="utf-8") == "nightly-ok"
        finally:
            await _cleanup_task(chat_datus_service, task)

    # ------ ask_user interaction e2e ------

    @pytest.mark.asyncio
    async def test_ask_user_interaction(self, chat_client, chat_datus_service):
        """prompt instructs LLM to call ask_user, submit via REST, agent completes."""
        session_id = unique_session_id("askuser_sess")
        task = await _start_task(
            chat_datus_service,
            "I want to know about schools in a specific county. "
            "Use the ask_user tool to ask me which county I'm interested in. "
            "Provide these options: Los Angeles, San Francisco, San Diego. "
            "After I answer, count the schools in that county.",
            session_id,
        )
        try:
            # Read the SSE stream until the user prompt arrives
            interaction_key = None
            async with asyncio.timeout(90):
                async for ev in chat_datus_service.task_manager.consume_events(task, start_from=0):
                    if ev.event != "message" or not hasattr(ev.data, "payload"):
                        continue
                    p = ev.data.payload
                    if not p or not p.content:
                        continue
                    for c in p.content:
                        if c.type == "user-interaction":
                            interaction_key = c.payload.get("interactionKey")
                            break
                    if interaction_key:
                        break

            if interaction_key is None:
                pytest.fail(f"LLM did not call ask_user (status={task.status}, events={len(task.events)})")

            # Submit choice
            body = (
                await chat_client.post(
                    "/api/v1/chat/user_interaction",
                    json={"session_id": session_id, "interaction_key": interaction_key, "input": ["Los Angeles"]},
                )
            ).json()
            assert body["success"] is True
            assert body["data"]["submitted"] is True

            # Wait for completion
            await asyncio.wait_for(asyncio.shield(task.asyncio_task), timeout=120)
            assert task.status == "completed", f"ask_user task should complete after submitted input, got {task.status}"

            # Response should mention Los Angeles
            dump = json.dumps(
                [ev.data.model_dump() if hasattr(ev.data, "model_dump") else str(ev.data) for ev in task.events]
            ).lower()
            assert "los angeles" in dump
        finally:
            await _cleanup_task(chat_datus_service, task)

    # ------ Invalid subagent → 404 ------

    @pytest.mark.asyncio
    async def test_invalid_subagent_404(self, chat_client):
        """streaming to a non-existent subagent returns 404."""
        resp = await chat_client.post(
            "/api/v1/chat/stream",
            json={"message": "test", "subagent_id": "nonexistent_xyz"},
        )
        assert resp.status_code == 404

    # ------ Error paths (no LLM call needed) ------

    @pytest.mark.asyncio
    async def test_error_paths(self, chat_client):
        """stop / resume / interaction / tool_result on non-existent sessions."""
        # stop
        body = (await chat_client.post("/api/v1/chat/stop", json={"session_id": "no_such"})).json()
        assert body["success"] is False

        # resume
        body = (await chat_client.post("/api/v1/chat/resume", json={"session_id": "no_such"})).json()
        assert body["success"] is False and body["errorCode"] == "TASK_NOT_FOUND"

        # user_interaction
        body = (
            await chat_client.post(
                "/api/v1/chat/user_interaction",
                json={"session_id": "no_such", "interaction_key": "k", "input": ["x"]},
            )
        ).json()
        assert body["success"] is False

        # tool_result
        body = (
            await chat_client.post(
                "/api/v1/chat/tool_result",
                json={"session_id": "no_such", "call_tool_id": "t", "tool_result": {"success": 1, "result": "x"}},
            )
        ).json()
        assert body["success"] is False


@pytest.mark.nightly
@pytest.mark.product_e2e
@pytest.mark.timeout(300)
def test_successful_chat_can_be_archived(tmp_path):
    """Archive the executed query from a live chat, then read back its CSV row."""
    from tests.integration.api.test_api import live_workflow_server

    question = (
        "Using SQL, return one row with a single column total: the sum of order amounts in the East region. "
        "Execute the final East-only aggregate with execute_sql, then return that SQL and its exact total."
    )
    with live_workflow_server(tmp_path) as (client, database):
        stream = client.post("/api/v1/chat/stream", json={"message": question, "subagent_id": "gen_sql"})
        stream.raise_for_status()
        events = parse_sse_body(stream.text)
        assert not find_events(events, "error"), events
        [session] = find_events(events, "session")
        sid = session["data"]["session_id"]
        [end] = find_events(events, "end")
        assert end["data"]["session_id"] == sid
        assert end["data"]["action_count"] > 0
        contents = [
            item
            for event in find_events(events, "message")
            if event["data"]["payload"]["role"] == "assistant"
            for item in event["data"]["payload"]["content"]
        ]
        queries = {
            item["payload"]["callToolId"]: item["payload"]["toolParams"]["sql"]
            for item in contents
            if item["type"] == "call-tool" and item["payload"]["toolName"] == "execute_sql"
        }
        with sqlite3.connect(database) as db:
            db.execute("PRAGMA query_only=ON")
            oracle = db.execute("SELECT SUM(amount) FROM orders WHERE region='East'").fetchall()
            # Archive the SQL attached to a successful tool result shown to the client.
            verified = [
                queries[item["payload"]["callToolId"]]
                for item in contents
                if item["type"] == "call-tool-result"
                and item["payload"]["toolName"] == "execute_sql"
                and item["payload"]["result"]["success"] == 1
                and str(oracle[0][0]) in json.dumps(item["payload"]["result"]["result"])
            ]
            # An exploratory GROUP BY can contain the same number alongside other regions.
            verified = [query for query in verified if db.execute(query).fetchall() == oracle]
            assert verified, contents
            sql = verified[-1]
            assert db.execute(sql).fetchall() == oracle

        response = client.post(
            "/api/v1/success-stories",
            json={
                "session_id": sid,
                "subagent_id": "gen_sql",
                "user_message": question,
                "sql": sql,
            },
        )
        response.raise_for_status()
        archived = response.json()
        assert archived["success"] is True, archived
        csv_path = tmp_path / ".datus" / "benchmark" / "gen_sql" / "success_story.csv"
        assert Path(archived["data"]["csv_path"]).resolve() == csv_path.resolve()
        with csv_path.open(encoding="utf-8", newline="") as saved:
            (row,) = csv.DictReader(saved)
        assert row["session_id"] == sid and row["subagent_name"] == "gen_sql"
        assert row["user_message"] == question and row["sql"] == sql
        assert row["timestamp"] == archived["data"]["timestamp"]
