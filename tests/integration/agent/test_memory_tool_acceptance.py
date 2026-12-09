# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0.

"""Memory tool results through the agent loop and model transport."""

import ast
from pathlib import Path

import pytest

from tests.helpers.product_acceptance import answer, tool_call
from tests.integration.agent.test_core_acceptance import product as product
from tests.integration.agent.test_core_acceptance import run_chat

pytestmark = [pytest.mark.acceptance, pytest.mark.timeout(30)]


@pytest.mark.asyncio
async def test_read_memory_reports_empty_state_before_first_save(product):
    config, server = product
    server.enqueue(
        tool_call("read_memory", {}, "call_read_memory"),
        answer("There are no saved memory entries yet."),
    )

    await run_chat(config, "Check whether any preferences have been saved.")

    result = next(
        message for message in server.requests[-1]["messages"] if message.get("tool_call_id") == "call_read_memory"
    )
    payload = ast.literal_eval(result["content"])
    assert payload["success"] == 1
    assert payload["result"] == {
        "message": "No memory entries are stored yet.",
        "lines": [],
        "next_start_line": None,
    }
    assert not (Path(config.project_root) / ".datus/memory/chat/MEMORY.md").exists()
