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


@pytest.mark.asyncio
async def test_fresh_session_recall_after_forgetting_a_saved_entry(product):
    config, server = product
    code = "ASTER-627"
    entry = f"- Fiscal calendar code: {code}"
    memory = Path(config.project_root) / ".datus/memory/chat/MEMORY.md"

    server.enqueue(
        tool_call("add_memory", {"content": entry}, "call_save_calendar"),
        answer("I saved the fiscal calendar code."),
    )
    saved, _ = await run_chat(config, f"Remember that our fiscal calendar code is {code}.")
    assert code in memory.read_text(encoding="utf-8")

    server.enqueue(
        tool_call("edit_memory", {"old_string": entry, "new_string": ""}, "call_forget_calendar"),
        answer("I removed the saved fiscal calendar code."),
    )
    forgotten, _ = await run_chat(config, "Forget the fiscal calendar code.")
    assert code not in memory.read_text(encoding="utf-8")

    fresh_idx = len(server.requests)
    server.enqueue(
        tool_call("read_memory", {}, "call_recall_calendar"),
        answer("There is no fiscal calendar code saved in memory."),
    )
    fresh, _ = await run_chat(config, "What fiscal calendar code do you remember for this project?")
    assert fresh.session_id not in {saved.session_id, forgotten.session_id}

    request = server.requests[fresh_idx]
    prompt = next(message["content"] for message in request["messages"] if message["role"] == "system")
    assert code not in prompt
    assert "<memory>\n(empty)\n</memory>" in prompt
    assert "treat <memory> (and read_memory if checking for fresher state) as the sole authority" in prompt
    assert "answer that it is not saved in memory and stop" in prompt
    assert "Do not search project files, git, databases, or shell tools for a recall-only question." in prompt
    assert "`.datus/memory/` — that subtree is hidden from filesystem tools" in prompt

    read = next(tool["function"] for tool in request["tools"] if tool["function"]["name"] == "read_memory")
    description = " ".join(read["description"].split())
    assert "authoritative live read of this agent's persistent memory" in description
    assert "Do not search filesystem, git, databases, or shell tools" in description

    payload = _tool_result(server.requests[fresh_idx + 1], "call_recall_calendar")
    assert payload["success"] == 1
    assert payload["result"] == {
        "message": "No memory entries are stored yet.",
        "lines": [],
        "next_start_line": None,
    }
