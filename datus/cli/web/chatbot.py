# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Web Chatbot server for Datus Agent.

Serves a React-based chatbot frontend (``@datus/web-chatbot`` UMD bundle)
backed by the standard Datus Agent API routes.  Replaces the former
Streamlit-based implementation with a lightweight FastAPI static-file server.
"""

import argparse
import asyncio
import json
import os
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from datus.agent.node.visual_artifact._artifact_html_renderer import CDN_BUNDLE_CSS, CDN_BUNDLE_JS
from datus.api.auth.access import configured_token
from datus.api.service import create_app
from datus.configuration.logging_config import resolve_logging_arguments
from datus.utils.loggings import configure_entrypoint_logging, get_logger

logger = get_logger(__name__)

_TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), "templates")

# CDN URLs used when --chatbot-dist is NOT provided (production mode).
# The v2 bundle also has classic JSX references that require a global React runtime.
_CDN_CHATBOT_VERSION = "~2.0.0"
_CDN_REACT_VERSION = "18.3.1"
_CDN_REACT_JS = f"https://unpkg.com/react@{_CDN_REACT_VERSION}/umd/react.production.min.js"
_CDN_CHATBOT_CSS = f"https://unpkg.com/@datus/web-chatbot@{_CDN_CHATBOT_VERSION}/dist/datus-chatbot.css"
_CDN_CHATBOT_JS = f"https://unpkg.com/@datus/web-chatbot@{_CDN_CHATBOT_VERSION}/dist/datus-chatbot.umd.js"

# Dev URLs used when --chatbot-dist IS provided (local development mode).
_DEV_CHATBOT_CSS = "/chatbot-assets/datus-chatbot.css"
_DEV_CHATBOT_JS = "/chatbot-assets/datus-chatbot.umd.js"
_DEV_REACT_JS = "/chatbot-assets/react.production.min.js"


def _build_agent_args(args: argparse.Namespace) -> argparse.Namespace:
    """Bridge CLI ``datus web`` arguments to the shape expected by
    ``create_app`` / ``DatusAPIService``.
    """
    resolve_logging_arguments(args)
    agent_args = argparse.Namespace(
        datasource=args.datasource,
        config=getattr(args, "config", None),
        debug=getattr(args, "debug", False),
        # Fields expected by DatusAPIService but not present in CLI args
        max_steps=20,
        workflow="chat_agentic",
        load_cp=None,
        # Standalone ``datus --web`` is served by the local backend and is not
        # hosted inside Datus Studio. Leave source unset so filesystem writes
        # execute through the backend instead of being proxied to a missing
        # Studio context.
        source=None,
        interactive=True,
        output_dir=getattr(args, "output_dir", "./output"),
        log_level=getattr(args, "log_level", None),
        log_level_source=getattr(args, "log_level_source", "default"),
        log_redact=getattr(args, "log_redact", {}),
        _logging_resolved=getattr(args, "_logging_resolved", False),
        # Forward the CLI permission override so ``load_agent_config`` applies
        # it for ``datus --web`` the same way it does for REPL / --print.
        permission_mode=getattr(args, "permission_mode", None),
    )
    return agent_args


def _read_template() -> str:
    """Read the HTML template from disk (once)."""
    template_path = os.path.join(_TEMPLATES_DIR, "index.html")
    with open(template_path, encoding="utf-8") as f:
        return f.read()


def create_web_app(args: argparse.Namespace) -> FastAPI:
    """Create the FastAPI application that serves both the API and the chatbot
    frontend.

    Parameters
    ----------
    args:
        Parsed CLI arguments from ``datus web``.
    """
    agent_args = _build_agent_args(args)
    app = create_app(agent_args)

    # ── Remove the default JSON root route registered by create_app()
    #    so we can replace it with the chatbot HTML page.
    app.routes[:] = [r for r in app.routes if not (hasattr(r, "path") and r.path == "/" and hasattr(r, "methods"))]

    # ── Resolve asset mode: local dist vs CDN ──────────────────────
    chatbot_dist = getattr(args, "chatbot_dist", None)
    use_local = False

    if chatbot_dist:
        chatbot_dist = os.path.abspath(os.path.expanduser(chatbot_dist))
        required_assets = [
            os.path.join(chatbot_dist, "datus-chatbot.css"),
            os.path.join(chatbot_dist, "datus-chatbot.umd.js"),
        ]
        if not os.path.isdir(chatbot_dist) or not all(os.path.isfile(p) for p in required_assets):
            logger.warning(f"Chatbot dist directory missing or incomplete: {chatbot_dist}. Falling back to CDN.")
        else:
            app.mount(
                "/chatbot-assets",
                StaticFiles(directory=chatbot_dist),
                name="chatbot-assets",
            )
            use_local = True
            logger.info(f"Dev mode: serving chatbot assets from {chatbot_dist}")

    if not use_local:
        logger.info("Production mode: loading chatbot assets from CDN")

    # ── Pick asset URLs based on mode ──────────────────────────────
    if use_local:
        chatbot_css, chatbot_js = _DEV_CHATBOT_CSS, _DEV_CHATBOT_JS
    else:
        chatbot_css, chatbot_js = _CDN_CHATBOT_CSS, _CDN_CHATBOT_JS

    react_js = (
        _DEV_REACT_JS
        if use_local and os.path.isfile(os.path.join(chatbot_dist, "react.production.min.js"))
        else _CDN_REACT_JS
    )

    # ── Render the HTML template ───────────────────────────────────
    html_template = _read_template()
    user_name = getattr(args, "user_name", None) or os.getenv("USER", "User")

    # Escape the HTML script delimiter in the inline JSON string.
    html_template = html_template.replace("{{ react_js }}", react_js).replace(
        "{{ user_name_json }}", json.dumps(user_name).replace("<", "\\u003c")
    )

    def render_page(css: str, js: str, title: str, button: str) -> str:
        return (
            html_template.replace("{{ chatbot_css }}", css)
            .replace("{{ chatbot_js }}", js)
            .replace("{{ title }}", title)
            .replace("{{ open_label }}", button)
        )

    chatbot_html = render_page(chatbot_css, chatbot_js, "Datus Chatbot", "Open chatbot")
    dashboard_css, dashboard_js = CDN_BUNDLE_CSS, CDN_BUNDLE_JS
    if report_dist := getattr(args, "report_dist", None):
        dist = Path(report_dist).expanduser().resolve()
        if not all((dist / name).is_file() for name in ("index.css", "index.umd.js")):
            raise ValueError("--report-dist requires index.css and index.umd.js for the web viewer")
        app.mount("/artifact-assets", StaticFiles(directory=dist), name="artifact-assets")
        dashboard_css, dashboard_js = "artifact-assets/index.css", "artifact-assets/index.umd.js"
    dashboard_html = render_page(dashboard_css, dashboard_js, "Datus Dashboard", "Open dashboard")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def chatbot_page(dashboard: str = "") -> HTMLResponse:
        return HTMLResponse(
            content=dashboard_html if dashboard else chatbot_html,
            headers={"Content-Security-Policy": "frame-ancestors 'none'"},
        )

    return app


def _schedule_browser_open(url: str, delay: float = 1.5) -> None:
    """Open ``url`` in the user's browser after ``delay`` seconds, in a daemon thread.

    Extracted as a module-level function so tests can patch it out reliably —
    patching ``webbrowser`` inside ``run_web_interface`` does not help because
    the patch is lifted as soon as the mocked ``uvicorn.run`` returns, while the
    daemon thread is still asleep and would then call the real ``webbrowser``.
    """

    def _open():
        time.sleep(delay)
        webbrowser.open(url)

    threading.Thread(target=_open, daemon=True).start()


def run_web_interface(args: argparse.Namespace) -> None:
    """Entry point called by ``datus web``.

    Creates the FastAPI app and starts uvicorn.
    """
    from datus.cli.web.config_manager import get_home_from_config
    from datus.utils.path_manager import set_current_path_manager

    configured_token()
    config_path = getattr(args, "config", None) or "conf/agent.yml"
    set_current_path_manager(get_home_from_config(config_path))
    configure_entrypoint_logging(args)

    host = getattr(args, "host", "localhost")
    port = getattr(args, "port", 8501)
    browser_host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    if ":" in browser_host:
        browser_host = f"[{browser_host}]"
    url = f"http://{browser_host}:{port}"

    if getattr(args, "subagent", ""):
        url += f"/?subagent={args.subagent}"

    logger.info("Starting Datus Web Interface...")
    logger.info(f"Datasource: {args.datasource}")
    logger.info(f"Server URL: {url}")

    app = create_web_app(args)

    _schedule_browser_open(url)

    try:
        # Use Config + Server + asyncio.run() instead of uvicorn.run() to avoid
        # loop_factory incompatibility with PyCharm/pydevd asyncio patches.
        config = uvicorn.Config(
            app,
            host=host,
            port=port,
            log_level=args.log_level.lower(),
            log_config=None,
        )
        server = uvicorn.Server(config)
        asyncio.run(server.serve())
    except KeyboardInterrupt:
        logger.info("Web server stopped")
