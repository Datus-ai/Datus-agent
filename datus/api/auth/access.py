"""Access controls shared by the standalone API and web servers."""

import os
import re
import secrets
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

TOKEN_HEADER = "X-Datus-API-Token"
_token_header = APIKeyHeader(name=TOKEN_HEADER, auto_error=False)
_host_pattern = r"\[[0-9a-fA-F:.]+\]|[a-zA-Z0-9_.-]+"
_authority = re.compile(rf"({_host_pattern})(?::([0-9]{{1,5}}))?")
_origin = re.compile(rf"https?://{_authority.pattern}")


def configured_token() -> str:
    token = os.environ.get("DATUS_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Set DATUS_API_TOKEN to a secret token before starting the API or web server.")
    return token


async def require_api_token(request: Request, token: Annotated[str | None, Security(_token_header)]) -> None:
    expected = getattr(request.app.state, "api_token", "")
    if not token or not secrets.compare_digest(token.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API token")


class BrowserAccessMiddleware:
    """Reject untrusted authorities and origins before CORS or route dispatch."""

    def __init__(self, app: ASGIApp, hosts: set[str], origins: list[str]):
        self.app = app
        if any(not re.fullmatch(_host_pattern, host) for host in hosts) or any(
            not _origin.fullmatch(origin) for origin in origins
        ):
            raise ValueError("DATUS_ALLOWED_HOSTS and DATUS_CORS_ORIGINS require explicit hosts and HTTP(S) origins")
        self.hosts = hosts
        self.origins = set(origins)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        hosts = headers.getlist("host")
        host = hosts[0].lower() if len(hosts) == 1 else ""
        match = _authority.fullmatch(host)
        if not match or match[1] not in self.hosts:
            await PlainTextResponse("Untrusted Host", status_code=400)(scope, receive, send)
            return

        origins = headers.getlist("origin")
        scheme = scope["scheme"]
        default_port = {"http": "80", "https": "443"}.get(scheme)
        authority = match[1] if match[2] == default_port else host
        if origins and (
            len(origins) != 1 or (origins[0] != f"{scheme}://{authority}" and origins[0] not in self.origins)
        ):
            await PlainTextResponse("Untrusted Origin", status_code=403)(scope, receive, send)
            return

        # Shared caches do not treat a custom token header as Authorization.
        async def send_private(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, send_private if TOKEN_HEADER in headers else send)


def install_browser_access(app: FastAPI) -> None:
    hosts = {"localhost", "127.0.0.1", "[::1]"}
    hosts.update(h.strip().lower() for h in os.getenv("DATUS_ALLOWED_HOSTS", "").split(",") if h.strip())
    origins = [o.strip() for o in os.getenv("DATUS_CORS_ORIGINS", "").split(",") if o.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware, allow_origins=origins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
        )
    app.add_middleware(BrowserAccessMiddleware, hosts=hosts, origins=origins)
