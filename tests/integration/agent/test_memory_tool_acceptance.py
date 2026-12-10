# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0.

"""Memory tool results through the agent loop and model transport."""

import ast
from pathlib import Path

import pytest

from datus.api.services.turn_stats import TurnStatsCollector, resolve_subagent
from tests.helpers.product_acceptance import answer, tool_call
from tests.integration.agent.test_core_acceptance import product as product
from tests.integration.agent.test_core_acceptance import run_chat

pytestmark = [pytest.mark.acceptance, pytest.mark.timeout(30)]


def _tool_result(request, call_id):
    message = next(item for item in request["messages"] if item.get("tool_call_id") == call_id)
    return ast.literal_eval(message["content"])


@pytest.mark.asyncio
async def test_read_memory_reports_empty_state_before_first_save(product):
    config, server = product
    server.enqueue(
        tool_call("read_memory", {}, "call_read_memory"),
        answer("There are no saved memory entries yet."),
    )

    await run_chat(config, "Check whether any preferences have been saved.")

    payload = _tool_result(server.requests[-1], "call_read_memory")
    assert payload["success"] == 1
    assert payload["result"] == {
        "message": "No memory entries are stored yet.",
        "lines": [],
        "next_start_line": None,
    }
    assert not (Path(config.project_root) / ".datus/memory/chat/MEMORY.md").exists()


@pytest.mark.asyncio
async def test_stale_memory_edit_reads_current_text_and_retries(product):
    config, server = product
    old_entry = "- Report cadence: monthly\n"
    current_entry = "- Report cadence: quarterly\n"
    updated_entry = "- Report cadence: weekly\n"
    other_entry = "- Include regional totals."
    memory = Path(config.project_root) / ".datus/memory/chat/MEMORY.md"
    memory.parent.mkdir(parents=True, exist_ok=True)
    memory.write_text(old_entry + other_entry, encoding="utf-8")

    server.enqueue(answer("The saved cadence is monthly."))
    reader, _ = await run_chat(config, "What cadence is saved?")

    server.enqueue(
        tool_call("edit_memory", {"old_string": old_entry, "new_string": current_entry}, "call_other_edit"),
        answer("Saved the quarterly cadence."),
    )
    writer, _ = await run_chat(config, "Save the quarterly cadence.")
    assert reader.session_id != writer.session_id
    assert memory.read_text(encoding="utf-8") == current_entry + other_entry

    def read_after_failed_edit(request):
        failed = _tool_result(request, "call_stale_edit")
        assert failed["success"] == 0
        assert "read_memory" in failed["error"]
        return tool_call("read_memory", {"query": "Report cadence"}, "call_current_memory")

    def retry_with_returned_text(request):
        page = _tool_result(request, "call_current_memory")
        assert page["success"] == 1
        lines = page["result"]["lines"]
        assert [line["text"] for line in lines] == [current_entry]
        return tool_call("edit_memory", {"old_string": lines[0]["text"], "new_string": updated_entry}, "call_retry")

    request_index = len(server.requests)
    server.enqueue(
        tool_call("edit_memory", {"old_string": old_entry, "new_string": updated_entry}, "call_stale_edit"),
        read_after_failed_edit,
        retry_with_returned_text,
        answer("Saved the weekly cadence."),
    )
    _, actions = await run_chat(config, "Please update the cadence to weekly.", node=reader)

    prompt = next(
        message["content"] for message in server.requests[request_index]["messages"] if message.get("role") == "system"
    )
    assert old_entry in prompt
    assert current_entry not in prompt
    assert _tool_result(server.requests[-1], "call_retry")["success"] == 1
    assert memory.read_text(encoding="utf-8") == updated_entry + other_entry

    collector = TurnStatsCollector(lambda name: resolve_subagent(config, name))
    for action in actions:
        collector.observe(action)
    _, tools = collector.finalize("completed", 0)
    edit = next(tool for tool in tools if tool.name == "edit_memory")
    assert (edit.calls, edit.failed, edit.success) == (2, 1, 1)
    assert edit.attempts.first.failed == 1
    assert edit.attempts.second.success == 1
    assert edit.attempts.after_first_failure.success == 1
