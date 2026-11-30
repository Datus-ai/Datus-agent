"""Real Slack/Feishu direct and group-message round trips. Use tenant-owned CI bot and human test identities."""

import asyncio
import http.client
import json
import os
import re
import secrets
import sqlite3
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import backoff
import httpx
import pytest

from datus.api.services.chat_task_manager import ChatTaskManager
from datus.gateway.adapters.feishu import FeishuAdapter
from datus.gateway.adapters.slack import SlackAdapter
from datus.gateway.bridge import ChannelBridge
from datus.gateway.models import ChannelConfig
from datus.utils.path_manager import reset_path_manager
from tests.helpers.product_acceptance import isolated_connectors, product_config

pytestmark = [pytest.mark.nightly, pytest.mark.product_e2e, pytest.mark.asyncio]


def credential(name):
    value = os.environ.get(name)
    if not value:
        pytest.fail(f"Missing nightly gateway credential: {name}", pytrace=False)
    return value


@pytest.fixture
def sales(tmp_path, monkeypatch):
    key = credential("DEEPSEEK_API_KEY")
    reset_path_manager()
    try:
        config = product_config(
            tmp_path,
            "",
            live_model={
                "type": "deepseek",
                "model": credential("CI_DEEPSEEK_MODEL_NAME"),
                "api_key": key,
                "max_tokens": 4096,
            },
        )
        config.current_datasource = "sales"
        monkeypatch.chdir(config.project_root)
        with sqlite3.connect(tmp_path / "sales.sqlite") as db:
            db.execute("UPDATE orders SET amount = ? WHERE id = 1", (1_000_000 + secrets.randbelow(8_000_000),))
            total = db.execute("SELECT sum(amount) FROM orders").fetchone()[0]
        with isolated_connectors():
            yield config, re.compile(rf"(?<!\d){total}(?!\d)")
    finally:
        reset_path_manager()


# The hidden sum is generated locally on each run and never appears in the message.
QUESTION = "Use execute_sql to sum all amounts in the orders table. Reply with the integer total without separators."


@asynccontextmanager
async def connected(adapter_class, name, options, config):
    manager = ChatTaskManager(default_interactive=False)
    channel = ChannelConfig(adapter=name, datasource="sales", verbose="quiet")
    adapter = adapter_class(f"nightly_{name}", options, ChannelBridge(config, manager), channel)
    try:
        await adapter.start()
        yield adapter
    finally:
        try:
            await adapter.stop()
        finally:
            await manager.shutdown()


@pytest.mark.parametrize("route", ["direct", "group"])
async def test_slack_sql_round_trip(sales, route):
    """Send as a human over Slack and read the bot's reply in the expected conversation."""
    config, expected = sales
    options = {
        "app_token": credential("DATUS_E2E_SLACK_APP_TOKEN"),
        "bot_token": credential("DATUS_E2E_SLACK_BOT_TOKEN"),
    }
    user_token = credential("DATUS_E2E_SLACK_USER_TOKEN")
    if not user_token.startswith("xoxp-"):
        pytest.fail("Use a dedicated Slack user OAuth token", pytrace=False)
    from slack_sdk.web.async_client import AsyncWebClient

    user = AsyncWebClient(token=user_token)
    async with connected(SlackAdapter, "slack", options, config) as adapter:
        assert isinstance(adapter._listen_task, asyncio.Task), "The nightly Slack bot could not authenticate"
        await asyncio.wait_for(asyncio.shield(adapter._listen_task), timeout=45)
        bot_user = adapter._bot_user_id
        assert bot_user, "The Slack token did not resolve to a bot identity"
        if route == "direct":
            dm = await user.conversations_open(users=bot_user)
            channel_id = dm["channel"]["id"]
            assert channel_id.startswith("D"), "Expected a direct message to the dedicated nightly bot"
            text = QUESTION
        else:
            channel_id = credential("DATUS_E2E_SLACK_GROUP_ID")
            text = f"<@{bot_user}> {QUESTION}"
        sent = await user.chat_postMessage(channel=channel_id, text=text)

        @backoff.on_predicate(backoff.constant, interval=6, jitter=None)
        async def matching_reply():
            if route == "direct":
                history = await user.conversations_history(channel=channel_id, oldest=sent["ts"], limit=15)
            else:
                history = await user.conversations_replies(channel=channel_id, ts=sent["ts"], limit=15)
            for message in history["messages"]:
                if message.get("user") == bot_user and expected.search(message.get("text", "").replace(",", "")):
                    return message
            return None

        try:
            async with asyncio.timeout(230):
                reply = await matching_reply()
            assert reply["ts"] != sent["ts"]
            assert reply["user"] == bot_user
        finally:
            # Delete only the user message created by this run.
            await user.chat_delete(channel=channel_id, ts=sent["ts"])


async def feishu_api(client, method, path, **kwargs):
    response = await client.request(method, path, **kwargs)
    response.raise_for_status()
    result = response.json()
    assert result["code"] == 0, f"Feishu {method} {path}: API error {result['code']}"
    return result.get("data", {})


@pytest.mark.parametrize("route", ["direct", "group"])
async def test_feishu_sql_round_trip(sales, route):
    """Send with user_access_token and verify the live Feishu application's reply."""
    config, expected = sales
    options = {
        "app_id": credential("DATUS_E2E_FEISHU_APP_ID"),
        "app_secret": credential("DATUS_E2E_FEISHU_APP_SECRET"),
        "bot_open_id": credential("DATUS_E2E_FEISHU_BOT_OPEN_ID"),
    }
    user_token = credential("DATUS_E2E_FEISHU_USER_ACCESS_TOKEN")
    async with (
        httpx.AsyncClient(
            base_url="https://open.feishu.cn/open-apis/",
            headers={"Authorization": f"Bearer {user_token}"},
            timeout=15,
        ) as user,
        connected(FeishuAdapter, "feishu", options, config) as adapter,
    ):
        # start() launches the SDK's connection on a worker thread. Wait for
        # the negotiated websocket so the first event cannot race the subscription.
        async with asyncio.timeout(45):
            while getattr(adapter._ws_client, "_conn", None) is None:
                await asyncio.sleep(0.25)
        recipient = options["bot_open_id"] if route == "direct" else credential("DATUS_E2E_FEISHU_GROUP_ID")
        text = QUESTION if route == "direct" else f'<at user_id="{options["bot_open_id"]}">Datus</at> {QUESTION}'
        sent = await feishu_api(
            user,
            "POST",
            "im/v1/messages",
            params={"receive_id_type": "open_id" if route == "direct" else "chat_id"},
            json={
                "receive_id": recipient,
                "msg_type": "text",
                "content": json.dumps({"text": text}),
            },
        )

        @backoff.on_predicate(backoff.constant, interval=3, jitter=None)
        async def matching_reply():
            messages = await feishu_api(
                user,
                "GET",
                "im/v1/messages",
                params={
                    "container_id_type": "chat",
                    "container_id": sent["chat_id"],
                    "start_time": int(sent["create_time"]) // 1000,
                    "sort_type": "ByCreateTimeDesc",
                    "page_size": 20,
                },
            )
            for message in messages["items"]:
                if route == "group" and message.get("parent_id") != sent["message_id"]:
                    continue
                sender = message["sender"]
                if sender["sender_type"] == "app" and sender["id"] == options["app_id"]:
                    if expected.search(message["body"]["content"].replace(",", "")):
                        return message
            return None

        try:
            async with asyncio.timeout(230):
                reply = await matching_reply()
            assert reply["message_id"] != sent["message_id"]
            assert reply["sender"]["id"] == options["app_id"]
        finally:
            await feishu_api(user, "DELETE", f"im/v1/messages/{sent['message_id']}")


@pytest.mark.parametrize("channel", ["slack", "feishu"])
async def test_notification_webhook_accepts_nightly_message(channel):
    """Exercise the channel-bound notification credential independently of bot conversations."""
    webhook = credential(f"{channel.upper()}_NOTIFY_CI_URL")
    message = f"Datus nightly notification check (run {os.environ.get('GITHUB_RUN_ID', 'local')})"
    payload = {"text": message} if channel == "slack" else {"msg_type": "text", "content": {"text": message}}
    # httpx logs the complete request URL at INFO, which would expose the webhook token.
    endpoint = urlsplit(webhook)
    assert endpoint.scheme == "https" and endpoint.hostname
    connection = http.client.HTTPSConnection(endpoint.hostname, endpoint.port, timeout=20)
    try:
        path = endpoint.path + ("?" + endpoint.query if endpoint.query else "")
        connection.request("POST", path, body=json.dumps(payload), headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        assert response.status == 200, f"{channel} webhook returned HTTP {response.status}"
        body = response.read()
    finally:
        connection.close()
    if channel == "slack":
        assert body.strip() == b"ok"
    else:
        receipt = json.loads(body)
        assert receipt.get("code", receipt.get("StatusCode")) == 0, "Feishu rejected the notification"
