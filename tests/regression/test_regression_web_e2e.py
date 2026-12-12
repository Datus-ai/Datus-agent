"""
Regression Tests: Web UI End-to-End (R-13)

Playwright browser tests for the web chatbot interface:
- Page loading and rendering
- Chat input interaction
- Query submission and LLM response
- SQL result display

Prerequisites:
    pip install playwright pytest-playwright
    playwright install chromium
    Set DATUS_TEST_CHATBOT_DIST to the published @datus/web-chatbot dist directory
    with react.production.min.js from react@18.3.1 added alongside the bundle.
    Set DATUS_TEST_ARTIFACT_DIST to the published @datus/web-artifact-render dist directory.
"""

import json
import os
import re
import secrets
import socket
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

from tests.integration.api.test_api_chat import parse_sse_body
from tests.nightly_requirements import import_required
from tests.web_e2e_support import local_chatbot_dist

requests = import_required("requests", reason="requests not installed")
import_required(
    "pytest_playwright",
    reason=("pytest-playwright not installed. Run: pip install pytest-playwright && playwright install chromium"),
)
playwright_sync_api = import_required(
    "playwright.sync_api",
    reason="playwright not installed. Run: pip install pytest-playwright && playwright install chromium",
)

expect = playwright_sync_api.expect

pytestmark = [pytest.mark.regression, pytest.mark.nightly]

PROJECT_ROOT = Path(__file__).parent.parent.parent


def _candidate_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _tail(path: Path, max_lines: int = 120) -> str:
    if not path.exists():
        return "<server log file was not created>"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) > max_lines:
        lines = [f"... omitted {len(lines) - max_lines} earlier line(s) ...", *lines[-max_lines:]]
    return "\n".join(lines)


def _terminate_process(proc: subprocess.Popen, timeout: int = 5) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=timeout)


@pytest.fixture(scope="module")
def web_artifacts(tmp_path_factory):
    configured = os.getenv("DATUS_WEB_E2E_ARTIFACT_DIR")
    path = Path(configured) if configured else tmp_path_factory.mktemp("web-e2e-artifacts")
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture(scope="module")
def web_token():
    return secrets.token_urlsafe(32)


@pytest.fixture(scope="module")
def web_server(web_artifacts, web_token):
    with _web_server(web_artifacts, web_token, PROJECT_ROOT / "tests/conf/agent.yml", "ssb_sqlite") as url:
        yield url


@contextmanager
def _web_server(web_artifacts, web_token, config, datasource, extra_args=()):
    """Start the FastAPI web server with the project's own config and datasource."""
    chatbot_dist = local_chatbot_dist()
    log_path = web_artifacts / "server.log"
    log_file = log_path.open("w", encoding="utf-8")
    proc = None
    last_failure = "server was not started"

    try:
        for attempt in range(3):
            web_port = _candidate_local_port()
            web_url = f"http://127.0.0.1:{web_port}"
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "datus.cli.main",
                    "--web",
                    "--chatbot-dist",
                    str(chatbot_dist),
                    "--port",
                    str(web_port),
                    "--host",
                    "127.0.0.1",
                    "--config",
                    str(config),
                    "--datasource",
                    datasource,
                    *extra_args,
                ],
                env={**os.environ, "DATUS_API_TOKEN": web_token},
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )

            for _ in range(30):
                if proc.poll() is not None:
                    last_failure = (
                        f"attempt {attempt + 1}: server exited before becoming ready "
                        f"with code {proc.returncode} at {web_url}"
                    )
                    break
                try:
                    resp = requests.head(f"{web_url}/api/v1/auth", headers={"X-Datus-API-Token": web_token}, timeout=2)
                    if resp.status_code == 204:
                        yield web_url
                        return
                except (requests.ConnectionError, requests.Timeout):
                    pass
                time.sleep(1)
            else:
                last_failure = f"attempt {attempt + 1}: server did not start within 30 seconds at {web_url}"

            _terminate_process(proc)
            proc = None

        pytest.fail(f"Failed to launch web server after retries: {last_failure}.\nServer log:\n{_tail(log_path)}")
    finally:
        if proc is not None:
            _terminate_process(proc, timeout=10)
        log_file.close()


@pytest.fixture
def web_page(page, web_server, web_token, web_artifacts, request):
    """Persist network, console, screenshot and trace evidence, including on reruns."""
    events = []
    # Browser smoke tests must render using local assets, without external services.
    page.route(
        "**/*", lambda route: route.continue_() if route.request.url.startswith(web_server + "/") else route.abort()
    )
    page.on("request", lambda req: events.append({"event": "request", "url": req.url}))
    page.on("response", lambda resp: events.append({"event": "response", "url": resp.url, "status": resp.status}))
    page.on(
        "requestfailed", lambda req: events.append({"event": "requestfailed", "url": req.url, "error": req.failure})
    )
    page.on("pageerror", lambda error: events.append({"event": "pageerror", "error": str(error)}))
    page.on("console", lambda msg: events.append({"event": "console", "type": msg.type, "text": msg.text}))
    stem = request.node.name
    page.context.tracing.start(screenshots=True, snapshots=True, sources=True)
    try:
        page.goto(web_server, wait_until="domcontentloaded")
        page.get_by_label("Datus API token").fill(web_token)
        with page.expect_response(lambda response: response.url == f"{web_server}/api/v1/config/datasources") as roster:
            page.get_by_role("button", name="Open chatbot").click()
        assert roster.value.status == 200
        yield page
    finally:
        try:
            page.screenshot(path=str(web_artifacts / f"{stem}.png"), timeout=5_000)
        except playwright_sync_api.Error as exc:
            events.append({"event": "screenshot_error", "error": str(exc)})
        page.context.tracing.stop(path=str(web_artifacts / f"{stem}.zip"))
        (web_artifacts / f"{stem}.json").write_text(json.dumps(events, indent=2) + "\n", encoding="utf-8")


@pytest.mark.regression
class TestWebE2E:
    """Playwright end-to-end tests for the web chatbot UI."""

    def test_page_loads(self, web_page):
        """R13-E01: Page loads successfully with chatbot root."""
        page = web_page
        expect(page.locator("#chatbot-root")).to_be_visible()
        expect(page.locator("#chatbot-root > *").first).to_be_visible(timeout=10_000)

    def test_chat_input_exists(self, web_page):
        """R13-E03: Chat input is visible and interactable."""
        page = web_page
        # The chatbot component should render an input area
        chat_input = page.locator("#chatbot-root textarea, #chatbot-root input[type='text']")
        expect(chat_input.first).to_be_visible(timeout=10_000)
        expect(chat_input.first).to_be_editable()
        chat_input.first.fill("Web UI smoke test")
        expect(chat_input.first).to_have_value("Web UI smoke test")

    @pytest.mark.product_e2e
    def test_chat_answers_with_executed_sql(self, web_page, web_server):
        """Submit from the browser and compare both the tool result and the displayed answer with SQLite."""
        database = PROJECT_ROOT / "tests" / "data" / "SSB.db"
        with sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True) as oracle:
            count = oracle.execute("SELECT COUNT(*) FROM customer WHERE c_region = 'EUROPE'").fetchone()[0]
        assert count > 0

        page = web_page
        root = page.locator("#chatbot-root")
        prompt = root.locator("textarea, input[type='text']").first
        prompt.fill(
            "Use execute_sql on the customer table to count customers whose c_region is EUROPE. "
            "Finish with a sentence in the form 'Europe has N customers', replacing N with the exact count."
        )
        with page.expect_response(
            lambda response: (
                response.url.split("?")[0] == f"{web_server}/api/v1/chat/stream" and response.request.method == "POST"
            )
        ) as stream:
            prompt.press("Enter")
        response = stream.value
        assert response.ok, f"Chat stream returned HTTP {response.status}"
        assert "text/event-stream" in response.headers.get("content-type", "")
        events = parse_sse_body(response.text())
        assert not [event["data"] for event in events if event["event"] == "error"]
        assert any(event["event"] == "end" for event in events), "Chat stream ended without completing the turn"
        sql_results = [
            content["payload"]["result"]["result"]
            for event in events
            if event["event"] == "message"
            for content in event["data"]["payload"]["content"]
            if content["type"] == "call-tool-result"
            and content["payload"]["toolName"] == "execute_sql"
            and content["payload"]["result"]["success"] == 1
        ]
        assert any(re.search(rf"\b{count}\b", json.dumps(result)) for result in sql_results), sql_results
        expect(root).to_contain_text(re.compile(rf"Europe has\s+{count}\s+customers", re.I), timeout=15_000)


def test_exported_dashboard_live_query(page, tmp_path, web_token):
    from datus.agent.node.visual_artifact.dashboard_html_renderer import render_dashboard_html

    renderer_dist = Path(os.environ["DATUS_TEST_ARTIFACT_DIST"])
    database = tmp_path / "sales.sqlite"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE orders (amount INTEGER)")
        db.executemany("INSERT INTO orders VALUES (?)", [(19,), (24,)])
    config = tmp_path / "agent.yml"
    config.write_text(
        yaml.safe_dump(
            {
                "agent": {
                    "home": str(tmp_path / ".datus"),
                    "project_root": str(tmp_path),
                    "services": {"datasources": {"sales": {"type": "sqlite", "uri": str(database)}}},
                }
            }
        )
    )
    board = tmp_path / "dashboards" / "orders"
    (board / "render").mkdir(parents=True)
    (board / "queries").mkdir()
    (board / "manifest.json").write_text(
        json.dumps(
            {
                "slug": "orders",
                "name": "Orders",
                "description": "Order totals",
                "kind": "dashboard",
                "created_at": "2026-01-01T00:00:00Z",
            }
        )
    )
    (board / "render/app.jsx").write_text("""
import React from 'react';
import { useDatusArtifact } from '@datus/web-artifact';
export default function App() {
  const { useQuerySql } = useDatusArtifact();
  const { data } = useQuerySql('queries/order_total');
  return <p>Order total {data?.rows?.[0]?.total}</p>;
}
""")
    (board / "queries/order_total.sql.j2").write_text("SELECT SUM(amount) AS total FROM orders")
    (board / "queries/order_total.params.json").write_text(
        json.dumps(
            {
                "slug": "order_total",
                "datasource": "sales",
                "params": [],
                "columns": [{"name": "total", "type": "integer"}],
                "saved_at": "2026-01-01T00:00:00Z",
                "sample_row_count": 1,
            }
        )
    )
    with _web_server(tmp_path, web_token, config, "sales", ("--report-dist", str(renderer_dist))) as web_url:
        endpoint = f"{web_url}/api/v1/dashboard/query"
        export = render_dashboard_html(project_root=tmp_path, dashboard_slug="orders", query_endpoint=endpoint)
        assert web_token not in export.read_text()
        page.route("https://**/*", lambda route: route.abort())
        page.goto(export.as_uri())
        page.get_by_role("link", name="Open live dashboard").click()
        page.get_by_label("Datus API token").fill(web_token)
        with page.expect_response(lambda res: res.url == endpoint and res.request.method == "POST") as query:
            page.get_by_role("button", name="Open dashboard").click()
        assert query.value.request.frame == page.main_frame
        assert query.value.request.headers["x-datus-api-token"] == web_token
        assert query.value.status == 200
        assert query.value.json()["data"]["rows"] == [{"total": 43}]
        expect(page.frame_locator("iframe").get_by_text("Order total 43")).to_be_visible()
