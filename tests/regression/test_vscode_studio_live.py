"""Open a real Datus Studio VSIX in desktop VS Code and browse this checkout's catalog."""

import hashlib
import json
import os
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
import requests
import yaml

from tests.regression.test_regression_web_e2e import PROJECT_ROOT, _candidate_local_port, _tail, _terminate_process

pytestmark = [pytest.mark.nightly, pytest.mark.product_e2e, pytest.mark.regression]

# Hash of the raw datus-studio-0.1.0.vsix inside the published distribution.
STUDIO_SHA256 = "c9836e9e846a125559679ef9215504862cc88fde47565b44fb5199a3309bb9a4"


def await_endpoint(url, process, log):
    deadline = time.monotonic() + 60
    while process.poll() is None and time.monotonic() < deadline:
        try:
            response = requests.get(url, timeout=2)
            if response.ok:
                return response.json()
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(0.25)
    pytest.fail(f"{url} did not become ready (process={process.poll()}).\n{_tail(log)}")


@contextmanager
def catalog_server(workspace, env):
    database = workspace / f"studio_{secrets.token_hex(5)}.sqlite"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE quarterly_sales (revenue INTEGER)")
    config = workspace / "agent.yml"
    config.write_text(
        yaml.safe_dump(
            {
                "agent": {
                    "home": str(workspace / "datus"),
                    "project_root": str(workspace),
                    "project_name": "studio",
                    "services": {"datasources": {"studio": {"type": "sqlite", "uri": str(database)}}},
                }
            }
        )
    )
    # The Studio settings pane reads the full agent configuration. Give it
    # only this test database; catalog browsing needs no model credentials.
    port = _candidate_local_port()
    endpoint = f"http://127.0.0.1:{port}"
    log = workspace / "backend.log"
    with log.open("w") as output:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "datus.cli.main",
                "--web",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--config",
                str(config),
                "--datasource",
                "studio",
            ],
            cwd=workspace,
            env={**env, "PYTHONPATH": str(PROJECT_ROOT)},
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            await_endpoint(f"{endpoint}/health", proc, log)
            catalog = requests.get(f"{endpoint}/api/v1/catalog/list", timeout=35).json()
            assert catalog["success"], catalog
            entry = next(row for row in catalog["data"]["databases"] if row["name"] == database.stem)
            assert entry["connection_status"] == "connected"
            assert any(obj["name"] == "quarterly_sales" for obj in entry["objects"])
            yield endpoint, database.stem
        finally:
            _terminate_process(proc)


def visible_webview_control(page, locator, description):
    from playwright.sync_api import Error

    deadline = time.monotonic() + 35
    while time.monotonic() < deadline:
        for frame in page.frames:
            if frame == page.main_frame or frame.is_detached():
                continue
            try:
                control = locator(frame).first
                if control.is_visible():
                    return control
            except Error:
                if not frame.is_detached():
                    raise
        page.wait_for_timeout(200)
    pytest.fail(f"Datus Studio did not show {description} in a webview")


def test_explorer_reads_live_sqlite_catalog(tmp_path, playwright):
    code = shutil.which("code")
    xvfb = shutil.which("xvfb-run")
    if not code or not xvfb:
        pytest.fail("Install desktop VS Code ('code'), Xvfb and xauth on the Linux nightly runner", pytrace=False)
    vsix = Path(os.environ.get("DATUS_E2E_STUDIO_VSIX", "")).expanduser().resolve()
    if not vsix.is_file() or hashlib.sha256(vsix.read_bytes()).hexdigest() != STUDIO_SHA256:
        pytest.fail("DATUS_E2E_STUDIO_VSIX must point to the pinned raw Datus Studio VSIX", pytrace=False)

    profile = tmp_path / "profile"
    user = profile / "User"
    user.mkdir(parents=True)
    (user / "settings.json").write_text(
        json.dumps(
            {
                "workbench.startupEditor": "none",
                "telemetry.telemetryLevel": "off",
                "extensions.autoUpdate": False,
                "extensions.autoCheckUpdates": False,
                "update.mode": "none",
            }
        )
    )
    (user / "keybindings.json").write_text(
        json.dumps(
            [
                {"key": "ctrl+shift+f8", "command": "datus.showSettings"},
                {"key": "ctrl+shift+f9", "command": "datusExplorer.focus"},
            ]
        )
    )
    # Neither the extension host nor the service must inherit CI secrets or a developer profile.
    env = {"HOME": str(tmp_path), "PATH": os.environ["PATH"], "LANG": "C.UTF-8"}
    common = [code, "--user-data-dir", str(profile), "--extensions-dir", str(tmp_path / "extensions")]
    subprocess.run(
        [*common, "--install-extension", str(vsix), "--force"], env=env, cwd=tmp_path, timeout=90, check=True
    )
    folder = tmp_path / "empty-workspace"
    folder.mkdir()
    with catalog_server(tmp_path, env) as (endpoint, db_name):
        port = _candidate_local_port()
        devtools = f"http://127.0.0.1:{port}"
        log = tmp_path / "desktop.log"
        with log.open("w") as output:
            desktop = subprocess.Popen(
                [
                    xvfb,
                    "-a",
                    *common,
                    "--locale=en",
                    "--new-window",
                    "--wait",
                    "--disable-gpu",
                    "--skip-welcome",
                    "--disable-workspace-trust",
                    "--remote-debugging-address=127.0.0.1",
                    f"--remote-debugging-port={port}",
                    str(folder),
                ],
                cwd=tmp_path,
                env=env,
                start_new_session=True,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
            try:
                await_endpoint(devtools + "/json/version", desktop, log)
                browser = playwright.chromium.connect_over_cdp(devtools, timeout=30_000)
                context = browser.contexts[0]
                # Electron can expose the workbench target while it is still about:blank.
                page = context.pages[0] if context.pages else context.wait_for_event("page")
                page.wait_for_url("**/workbench*.html*", timeout=45_000)
                page.locator(".monaco-workbench").wait_for()
                page.keyboard.press("Control+Shift+F8")
                field = visible_webview_control(
                    page, lambda frame: frame.get_by_placeholder("Enter HTTP endpoint URL"), "Endpoint Settings"
                )
                # The extension persists the endpoint and reloads the workbench on change.
                with page.expect_event("load", timeout=30_000):
                    field.fill(endpoint)
                page.locator(".monaco-workbench").wait_for()
                page.keyboard.press("Control+Shift+F9")
                visible_webview_control(page, lambda frame: frame.get_by_text(db_name, exact=True), db_name)
            finally:
                try:
                    os.killpg(desktop.pid, signal.SIGTERM)
                    desktop.wait(timeout=10)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    os.killpg(desktop.pid, signal.SIGKILL)
                    desktop.wait(timeout=5)
