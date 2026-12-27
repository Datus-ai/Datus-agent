# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unit tests for ``datus/agent/node/context_rewriter.py``.

Covers the pure helpers (format detection, token estimate, view shaping) and
the per-run :class:`MidTurnCompactor` state machine against a scripted node
double. The end-to-end behaviour inside a real agents-SDK loop lives in
``tests/unit_tests/models/test_base.py``.
"""

from __future__ import annotations

import json
from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock

import pytest

from datus.agent.node.compact_prompts import MID_TURN_RESUME_PREFIX, build_mid_turn_resume_message
from datus.agent.node.context_rewriter import (
    MidTurnCompactor,
    build_assistant_item,
    build_mid_turn_view,
    build_user_item,
    detect_item_format,
    extract_user_text,
    find_turn_request,
    response_ends,
    select_current_turn_user_items,
)
from datus.configuration.agent_config import CompactConfig
from datus.storage.session_state import ContextState
from datus.utils.token_estimate import estimate_tokens

# ---------------------------------------------------------------------------
# Item builders
# ---------------------------------------------------------------------------


def _user(text: str) -> Dict[str, Any]:
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


def _plain_user(text: str) -> Dict[str, Any]:
    """The shape the SDK gives a string prompt: no ``type``, string content."""
    return {"role": "user", "content": text}


def _assistant(text: str) -> Dict[str, Any]:
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def _call(call_id: str, name: str = "execute_sql") -> Dict[str, Any]:
    return {"type": "function_call", "call_id": call_id, "name": name, "arguments": "{}"}


def _out(call_id: str, text: str = "ok") -> Dict[str, Any]:
    return {"type": "function_call_output", "call_id": call_id, "output": text}


def _anth_user(text: str) -> Dict[str, Any]:
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _anth_tool_result(tool_use_id: str, text: str = "ok") -> Dict[str, Any]:
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use_id, "content": text}]}


def _anth_assistant_tool_use(tool_use_id: str) -> Dict[str, Any]:
    return {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "running"},
            {"type": "tool_use", "id": tool_use_id, "name": "execute_sql", "input": {}},
        ],
    }


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class TestResponseEnds:
    def test_each_response_ends_once_in_both_formats(self):
        reasoning = {"type": "reasoning", "summary": [], "encrypted_content": "sealed"}
        responses = [
            _plain_user("ask"),
            *(reasoning, _assistant("two lookups"), _call("c1"), _call("c2")),
            *(_out("c1"), _out("c2"), _user("inserted")),
            {"type": "web_search_call", "id": "ws1"},
            _assistant("done"),
            _user("next"),
        ]
        assert response_ends(responses) == [5, 10]
        anthropic = [
            _anth_user("ask"),
            _anth_assistant_tool_use("t1"),
            _anth_tool_result("t1"),
            _anth_tool_result("t2"),
            _anth_user("inserted"),
            {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
        ]
        assert response_ends(anthropic) == [2, 6]

    def test_history_without_a_response_has_no_end(self):
        assert response_ends([]) == []
        assert response_ends([_user("ask"), _out("c1")]) == []


class TestDetectItemFormat:
    def test_responses_message_item(self):
        assert detect_item_format([_user("hi")]) == "responses"

    def test_responses_function_call(self):
        assert detect_item_format([_plain_user("hi"), _call("c1")]) == "responses"

    def test_anthropic_text_blocks(self):
        assert detect_item_format([_anth_user("hi")]) == "anthropic"

    def test_anthropic_tool_result(self):
        assert detect_item_format([_anth_tool_result("t1")]) == "anthropic"

    def test_string_content_defaults_to_responses(self):
        assert detect_item_format([_plain_user("hi")]) == "responses"

    def test_empty_defaults_to_responses(self):
        assert detect_item_format([]) == "responses"


class TestExtractUserText:
    def test_string_content(self):
        assert extract_user_text(_plain_user("hello")) == "hello"

    def test_input_text_blocks(self):
        assert extract_user_text(_user("hello")) == "hello"

    def test_anthropic_text_blocks(self):
        assert extract_user_text(_anth_user("hello")) == "hello"

    def test_tool_result_only_is_not_user_text(self):
        assert extract_user_text(_anth_tool_result("t1")) is None

    def test_assistant_is_none(self):
        assert extract_user_text(_assistant("x")) is None

    def test_non_dict_is_none(self):
        assert extract_user_text("nope") is None


class TestSelectCurrentTurnUserItems:
    def test_anchors_on_the_turn_request_by_identity(self):
        request = _plain_user("current ask")
        items = [_user("old ask"), _assistant("old answer"), request, _call("c1"), _out("c1")]
        assert select_current_turn_user_items(items, request, "responses") == [request]

    def test_anchors_by_equality_when_identity_is_lost(self):
        items = [_user("old ask"), _assistant("old answer"), _plain_user("current ask"), _call("c1"), _out("c1")]
        anchor = {"role": "user", "content": "current ask"}  # equal, not identical
        assert select_current_turn_user_items(items, anchor, "responses") == [items[2]]

    def test_keeps_later_inserts_and_drops_resume_messages(self):
        request = _plain_user("current ask")
        resume = build_user_item(build_mid_turn_resume_message(), "responses")
        insert = _user("also check refunds")
        items = [request, _assistant("summary"), resume, _call("c2"), _out("c2"), insert]
        assert select_current_turn_user_items(items, request, "responses") == [request, insert]

    def test_falls_back_to_newest_real_user_message_without_anchor(self):
        items = [_user("old"), _assistant("a"), _user("newest"), _call("c1"), _out("c1")]
        assert select_current_turn_user_items(items, None, "responses") == [items[2]]

    def test_anthropic_tool_results_are_not_user_messages(self):
        request = _anth_user("ask")
        items = [request, _anth_assistant_tool_use("t1"), _anth_tool_result("t1", "big"), _anth_tool_result("t2")]
        assert select_current_turn_user_items(items, request, "anthropic") == [request]

    def test_anthropic_mixed_user_message_drops_tool_result_blocks(self):
        request = _anth_user("ask")
        mixed = {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "r"},
                {"type": "text", "text": "and also this"},
            ],
        }
        items = [request, _anth_assistant_tool_use("t1"), mixed]
        kept = select_current_turn_user_items(items, request, "anthropic")
        assert kept[0] is request
        assert kept[1] == {"role": "user", "content": [{"type": "text", "text": "and also this"}]}

    def test_no_user_messages_gives_empty(self):
        assert select_current_turn_user_items([_assistant("a"), _call("c"), _out("c")], None, "responses") == []


class TestFindTurnRequest:
    def test_newest_real_user_message(self):
        items = [_user("old"), _assistant("a"), _plain_user("new"), _call("c1")]
        assert find_turn_request(items) is items[2]

    def test_skips_resume_messages(self):
        items = [_user("ask"), build_user_item(build_mid_turn_resume_message(), "responses")]
        assert find_turn_request(items) is items[0]

    def test_none_without_users(self):
        assert find_turn_request([_assistant("a")]) is None


class TestBuildMidTurnView:
    def test_identical_follow_up_does_not_move_the_current_turn_boundary(self):
        request = _plain_user("Continue")
        updates = [_plain_user("Use paid orders"), _plain_user("Continue")]
        view = build_mid_turn_view(
            [_plain_user("old"), request, *updates], "Recap", item_format="responses", turn_request=request
        )
        assert view[:-2] == [request, *updates]

    def test_history_retains_only_user_text_from_mixed_blocks(self):
        mixed = _anth_tool_result("tool-1", "large result")
        mixed["content"].extend(
            [
                {"type": "text", "text": "Use UTC"},
                {"type": "image", "source": {"type": "base64", "data": "AAAA"}},
                {"type": "text", "text": "Exclude refunds"},
            ]
        )
        request = _anth_user("Check totals")
        expected = "Use UTC\nExclude refunds"
        view = build_mid_turn_view(
            [_anth_user("older"), mixed, _anth_tool_result("tool-2"), request],
            "Recap",
            item_format="anthropic",
            turn_request=request,
            history_max_chars=len(expected),
        )
        assert view[:-2] == [_anth_user(expected), request]

    def test_responses_shape(self):
        request = _plain_user("analyse refunds")
        items = [
            _user("older"),
            _assistant("earlier"),
            request,
            _call("c1"),
            _out("c1", "x" * 50),
            _call("c2"),
            _out("c2"),
        ]
        view = build_mid_turn_view(items, "SUMMARY --- jsonl", item_format="responses", turn_request=request)
        assert view == [
            request,
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "SUMMARY --- jsonl"}]},
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": build_mid_turn_resume_message()}],
            },
        ]
        # Nothing from before the boundary survives: no tool calls, no old turns.
        assert not any(it.get("type") in ("function_call", "function_call_output") for it in view)
        assert view[-1]["content"][0]["text"].startswith(MID_TURN_RESUME_PREFIX)

    def test_anthropic_shape_starts_and_ends_with_user(self):
        request = _anth_user("analyse refunds")
        items = [request, _anth_assistant_tool_use("t1"), _anth_tool_result("t1")]
        view = build_mid_turn_view(items, "SUMMARY", item_format="anthropic", turn_request=request)
        assert view == [
            request,
            {"role": "assistant", "content": [{"type": "text", "text": "SUMMARY"}]},
            {"role": "user", "content": [{"type": "text", "text": build_mid_turn_resume_message()}]},
        ]
        assert view[0]["role"] == "user" and view[-1]["role"] == "user"
        assert all(isinstance(m["content"], list) and m["content"] for m in view)

    def test_inserts_of_the_turn_are_kept_verbatim_before_the_summary(self):
        request = _plain_user("ask")
        insert = _user("also refunds by region")
        items = [request, _call("c1"), _out("c1"), insert, _call("c2"), _out("c2")]
        view = build_mid_turn_view(items, "S", item_format="responses", turn_request=request)
        assert view[:2] == [request, insert]
        assert view[2] == build_assistant_item("S", "responses")


# ---------------------------------------------------------------------------
# MidTurnCompactor
# ---------------------------------------------------------------------------


class _FakeNode:
    """Node double exposing exactly what ``MidTurnCompactor`` touches."""

    def __init__(self, *, context_length: int = 1000, output_reserve: int = 0) -> None:
        self.context_length = context_length
        self._context_state = ContextState()
        self._responses_in_request = 0
        self._request_model = ""
        self._compact_cfg = CompactConfig()
        self._output_reserve = output_reserve
        self.compact_mid_turn = AsyncMock(return_value={"mode": "noop", "success": True})

    def _mid_turn_output_reserve(self) -> int:
        return self._output_reserve

    def report_usage(self, input_tokens: int, output_tokens: int) -> None:
        """Record the usage of the request just prepared, like ``TokenUsageHook`` does."""
        self._context_state = ContextState(input_tokens, output_tokens, self._responses_in_request, self._request_model)

    def script_major(self, summary: str = "SUMMARY") -> None:
        """Make ``compact_mid_turn`` rebuild the view like the real node does."""

        async def _compact(
            items,
            *,
            item_format,
            base_tokens,
            tail_start,
            instruction,
            tools,
            turn_request,
            reason,
            first_call=False,
            archive_history=False,
            pending_user_turns=0,
            output_tokens=None,
        ):
            if first_call and estimate_tokens(items) < self.context_length * 0.9:
                return {"mode": "noop", "success": True}
            view = build_mid_turn_view(items, summary, item_format=item_format, turn_request=turn_request)
            self._context_state = ContextState()  # a rewrite invalidates the measurement
            return {"mode": "major", "success": True, "items": view, "summary": summary}

        self.compact_mid_turn = AsyncMock(side_effect=_compact)


class TestViewOf:
    def test_no_overlay_returns_a_copy(self):
        compactor = MidTurnCompactor(_FakeNode())
        raw = [_plain_user("a"), _call("c1")]
        view = compactor.view_of(raw)
        assert view == raw and view is not raw

    def test_overlay_replaces_the_recorded_prefix_only(self):
        compactor = MidTurnCompactor(_FakeNode())
        compactor._prefix_len = 3
        compactor._replacement = [_user("R")]
        raw = [_plain_user("a"), _call("c1"), _out("c1"), _call("c2"), _out("c2")]
        assert compactor.view_of(raw) == [_user("R"), _call("c2"), _out("c2")]

    def test_pins_are_spliced_at_their_raw_offset(self):
        compactor = MidTurnCompactor(_FakeNode())
        raw = [_plain_user("a"), _call("c1"), _out("c1")]
        compactor.pin_insert(3, _user("INSERT"))
        raw_later = raw + [_call("c2"), _out("c2")]
        assert compactor.view_of(raw_later) == raw + [_user("INSERT"), _call("c2"), _out("c2")]

    def test_pin_offset_never_precedes_the_overlay(self):
        compactor = MidTurnCompactor(_FakeNode())
        compactor._prefix_len = 2
        compactor._replacement = [_user("R")]
        compactor.pin_insert(1, _user("INSERT"))  # stale offset inside the compacted prefix
        raw = [_plain_user("a"), _call("c1"), _out("c1")]
        assert compactor.view_of(raw) == [_user("R"), _user("INSERT"), _out("c1")]


class TestRewriteSdkInput:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("shape", ["responses", "anthropic", "string"])
    async def test_saved_summary_restores_legacy_references_without_compacting(self, tmp_path, shape):
        """Resuming a small saved summary must expose readable archived results."""
        import copy
        import hashlib
        from pathlib import Path
        from types import SimpleNamespace

        from datus.utils.tool_result_store import ACTIVE_RESULT_STORE, ToolResultStore, json_text

        store = ToolResultStore(SimpleNamespace(dir=tmp_path))
        wire = json_text({"result": {"columns": [{"name": f"column_{i}"} for i in range(4000)]}})
        rid = hashlib.sha256(wire.encode()).hexdigest()
        store.root.mkdir()
        (store.root / f"{rid}.raw").write_text(wire)
        (store.root / f"{rid}.json").write_text(json_text({"sha256": rid}))
        native = {"tool": "list_tables", "snapshot_id": "snapshot:123", "offset": 200}
        refs = [{"result_id": rid, "section": "columns", "next_cursor": "next"}, native]
        text = (
            "Continue inspecting columns.\n\n"
            "Exact recent tool-result references retained by the runtime. Copy identifiers and cursors verbatim; "
            "use read_tool_result to continue, or the history below for older results.\n"
            f"<tool_result_references>\n{json_text(refs)}\n</tool_result_references>"
        )
        summary = _assistant(text) if shape == "responses" else _anth_user(text)
        summary["role"] = "assistant"
        image = {"type": "image", "source": {"data": "image"}}
        if shape == "string":
            summary["content"] = text
        else:
            summary["content"].append(image)
        raw = [summary, _plain_user("Continue")]
        before = copy.deepcopy(raw)
        node = _FakeNode(context_length=100_000)
        node._get_tool_result_store = lambda: store
        compactor = MidTurnCompactor(node)
        rewrite = compactor.rewrite_native_messages if shape == "anthropic" else compactor.rewrite_sdk_input
        token = ACTIVE_RESULT_STORE.set(None)
        try:
            restored = await rewrite(raw)
            assert compactor.compactions == 0
            assert raw == before
            content = restored[0]["content"]
            updated = content if isinstance(content, str) else content[0]["text"]
            new_refs = json.loads(updated.split("<tool_result_references>")[1].split("</tool_result_references>")[0])
            assert new_refs[1] == native
            assert new_refs[0]["read_with"] == "read_file"
            recovered = "".join(
                json.loads(line)["text"] for line in Path(new_refs[0]["archive_path"]).read_text().splitlines()
            )
            assert recovered == wire
            assert "use read_file to continue" in updated
            media = content[1:] if isinstance(content, list) else []
            assert media == ([image] if shape != "string" else [])
            assert all(block is image for block in media)
            assert await rewrite(raw) == restored
        finally:
            ACTIVE_RESULT_STORE.reset(token)

    @pytest.mark.asyncio
    async def test_first_call_checks_capacity_and_anchors_the_turn_request(self):
        node = _FakeNode()
        compactor = MidTurnCompactor(node)
        raw = [_user("old"), _assistant("a"), _plain_user("current")]
        assert await compactor.rewrite_sdk_input(raw) == raw
        node.compact_mid_turn.assert_awaited_once()
        assert node.compact_mid_turn.await_args.kwargs["first_call"] is True
        assert compactor._turn_request is raw[2]

    @pytest.mark.asyncio
    async def test_second_call_installs_the_view_and_replays_it(self):
        node = _FakeNode()
        node.script_major()
        compactor = MidTurnCompactor(node)
        request = _plain_user("current")
        raw1 = [request]
        await compactor.rewrite_sdk_input(raw1)
        raw2 = raw1 + [_call("c1"), _out("c1", "x" * 200)]
        view2 = await compactor.rewrite_sdk_input(raw2)
        assert view2 == build_mid_turn_view(raw2, "SUMMARY", item_format="responses", turn_request=request)
        assert compactor.compactions == 1
        # Next call: the context is small again, so the node reports noop; the
        # overlay is re-applied and the new items are appended.
        node.compact_mid_turn = AsyncMock(return_value={"mode": "noop", "success": True})
        raw3 = raw2 + [_call("c2"), _out("c2")]
        view3 = await compactor.rewrite_sdk_input(raw3)
        assert view3 == view2 + [_call("c2"), _out("c2")]
        assert compactor.compactions == 1

    @pytest.mark.asyncio
    async def test_noop_passes_the_raw_input_through(self):
        node = _FakeNode()
        compactor = MidTurnCompactor(node)
        raw1 = [_plain_user("current")]
        await compactor.rewrite_sdk_input(raw1)
        raw2 = raw1 + [_call("c1"), _out("c1")]
        assert await compactor.rewrite_sdk_input(raw2) == raw2
        assert compactor.compactions == 0

    @pytest.mark.asyncio
    async def test_exception_keeps_the_view_and_counts_a_failure(self):
        node = _FakeNode()
        node.compact_mid_turn = AsyncMock(side_effect=RuntimeError("boom"))
        compactor = MidTurnCompactor(node, max_failures=2)
        raw1 = [_plain_user("current")]
        await compactor.rewrite_sdk_input(raw1)
        raw2 = raw1 + [_call("c1"), _out("c1")]
        assert await compactor.rewrite_sdk_input(raw2) == raw2
        assert await compactor.rewrite_sdk_input(raw2) == raw2
        assert compactor._disabled is True
        node.compact_mid_turn.reset_mock()
        await compactor.rewrite_sdk_input(raw2)
        node.compact_mid_turn.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_three_failed_results_trip_the_breaker(self):
        node = _FakeNode()
        node.compact_mid_turn = AsyncMock(return_value={"mode": "major", "success": False})
        compactor = MidTurnCompactor(node)
        raw = [_plain_user("current")]
        await compactor.rewrite_sdk_input(raw)
        for _ in range(5):
            await compactor.rewrite_sdk_input(raw + [_call("c"), _out("c")])
        assert node.compact_mid_turn.await_count == 3
        assert compactor._disabled is True

    @pytest.mark.asyncio
    async def test_major_error_after_a_successful_archive_installs_the_view_but_counts(self):
        node = _FakeNode()
        archived = [_plain_user("current"), _call("c1"), _out("c1", "[DATUS_ARCHIVED] path=p preview=x")]
        node.compact_mid_turn = AsyncMock(
            return_value={"mode": "minor", "success": True, "items": archived, "major_error": "llm down"}
        )
        compactor = MidTurnCompactor(node)
        raw1 = [_plain_user("current")]
        await compactor.rewrite_sdk_input(raw1)
        view = await compactor.rewrite_sdk_input(raw1 + [_call("c1"), _out("c1", "x" * 500)])
        assert view == archived
        assert compactor._failures == 2

    @pytest.mark.asyncio
    async def test_success_resets_the_failure_counter(self):
        node = _FakeNode()
        node.compact_mid_turn = AsyncMock(return_value={"mode": "major", "success": False})
        compactor = MidTurnCompactor(node)
        raw = [_plain_user("current")]
        await compactor.rewrite_sdk_input(raw)
        await compactor.rewrite_sdk_input(raw + [_call("c"), _out("c")])
        assert compactor._failures == 2
        node.script_major()
        await compactor.rewrite_sdk_input(raw + [_call("c"), _out("c")])
        assert compactor._failures == 0

    @pytest.mark.asyncio
    async def test_interrupted_run_skips_compaction(self):
        node = _FakeNode()
        controller = MagicMock(is_interrupted=True)
        compactor = MidTurnCompactor(node, interrupt_controller=controller)
        raw = [_plain_user("current")]
        await compactor.rewrite_sdk_input(raw)
        await compactor.rewrite_sdk_input(raw + [_call("c"), _out("c")])
        node.compact_mid_turn.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_unknown_window_only_checks_history_on_first_call(self):
        node = _FakeNode(context_length=0)
        compactor = MidTurnCompactor(node)
        raw = [_plain_user("current")]
        await compactor.rewrite_sdk_input(raw)
        await compactor.rewrite_sdk_input(raw + [_call("c"), _out("c")])
        node.compact_mid_turn.assert_awaited_once()
        assert node.compact_mid_turn.await_args.kwargs["archive_history"] is True

    @pytest.mark.asyncio
    async def test_stale_overlay_is_dropped_when_the_raw_list_no_longer_matches(self):
        node = _FakeNode()
        node.script_major()
        compactor = MidTurnCompactor(node)
        raw1 = [_plain_user("current")]
        await compactor.rewrite_sdk_input(raw1)
        await compactor.rewrite_sdk_input(raw1 + [_call("c1"), _out("c1")])
        assert compactor._prefix_len == 3
        # A brand-new run (e.g. a retried Runner) hands over a shorter raw list.
        fresh = [_plain_user("current")]
        assert await compactor.rewrite_sdk_input(fresh) == fresh
        assert compactor._prefix_len == 0

    @pytest.mark.asyncio
    async def test_on_start_resets_everything(self):
        node = _FakeNode()
        node.script_major()
        compactor = MidTurnCompactor(node)
        raw1 = [_plain_user("current")]
        await compactor.rewrite_sdk_input(raw1)
        await compactor.rewrite_sdk_input(raw1 + [_call("c1"), _out("c1")])
        assert compactor.compactions == 1
        await compactor.on_start(None, None)
        assert compactor.compactions == 0
        assert compactor._prefix_len == 0
        assert compactor._calls == 0
        assert compactor.view_of(raw1) == raw1

    @pytest.mark.asyncio
    async def test_disabled_when_the_compacted_view_is_still_over_threshold(self):
        node = _FakeNode(context_length=10)  # absurdly small window: nothing fits
        node.script_major(summary="x" * 200)
        compactor = MidTurnCompactor(node)
        raw1 = [_plain_user("current")]
        await compactor.rewrite_sdk_input(raw1)
        await compactor.rewrite_sdk_input(raw1 + [_call("c1"), _out("c1")])
        assert compactor.compactions == 1
        assert compactor._disabled is True


class TestRewriteNativeMessages:
    @pytest.mark.asyncio
    async def test_first_call_checks_capacity_without_changing_small_input(self):
        node = _FakeNode()
        compactor = MidTurnCompactor(node)
        messages = [
            _anth_user("old"),
            {"role": "assistant", "content": [{"type": "text", "text": "a"}]},
            _anth_user("now"),
        ]
        assert await compactor.rewrite_native_messages(messages) is None
        assert compactor._turn_request is messages[2]
        node.compact_mid_turn.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_second_call_returns_the_node_view(self):
        node = _FakeNode()
        node.script_major()
        compactor = MidTurnCompactor(node)
        request = _anth_user("now")
        first = [request]
        await compactor.rewrite_native_messages(first)
        second = first + [_anth_assistant_tool_use("t1"), _anth_tool_result("t1", "x" * 100)]
        view = await compactor.rewrite_native_messages(second)
        assert view == build_mid_turn_view(second, "SUMMARY", item_format="anthropic", turn_request=request)
        assert node.compact_mid_turn.await_args.kwargs["item_format"] == "anthropic"

    @pytest.mark.asyncio
    async def test_noop_returns_none(self):
        node = _FakeNode()
        compactor = MidTurnCompactor(node)
        first = [_anth_user("now")]
        await compactor.rewrite_native_messages(first)
        assert await compactor.rewrite_native_messages(first + [_anth_tool_result("t1")]) is None


def _responses_turn(calls, *, answered=True):
    """One model response with ``calls`` parallel tool calls, and their results."""
    return [*(_call(c) for c in calls), *(_out(c, "row " * 50) for c in calls if answered)]


def _anthropic_turn(calls):
    blocks = [{"type": "tool_use", "id": c, "name": "execute_sql", "input": {}} for c in calls]
    return [{"role": "assistant", "content": blocks}, *(_anth_tool_result(c, "row " * 50) for c in calls)]


class TestMeasuredUsagePlusNewItems:
    """Occupancy is the reported input and output plus an estimate of what the model has not seen."""

    FORMATS = {
        "responses": (_user, _assistant, _responses_turn),
        "anthropic": (
            _anth_user,
            lambda text: {"role": "assistant", "content": [{"type": "text", "text": text}]},
            _anthropic_turn,
        ),
    }

    @staticmethod
    async def _prepare(node, item_format, items, compactor=None):
        """Prepare one request and return ``(base_tokens, unseen items)``."""
        compactor = compactor or MidTurnCompactor(node)
        if item_format == "responses":
            await compactor.rewrite_sdk_input(items)
        else:
            await compactor.rewrite_native_messages(items)
        kwargs = node.compact_mid_turn.await_args.kwargs
        return kwargs["base_tokens"], items[kwargs["tail_start"] :]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("item_format", ["responses", "anthropic"])
    async def test_within_a_turn_and_across_turns(self, item_format):
        user, assistant, tool_turn = self.FORMATS[item_format]
        node = _FakeNode(context_length=100_000)
        compactor = MidTurnCompactor(node)

        history = [user("first question")]
        base, unseen = await self._prepare(node, item_format, history, compactor)
        assert (base, unseen) == (estimate_tokens(history) + compactor._overhead_tokens(), [])

        # Parallel tool calls are one response; all of their results are new.
        node.report_usage(5000, 120)
        results = tool_turn(["c1", "c2", "c3"])
        history += results
        inserted = user("also check refunds")
        history.append(inserted)
        assert await self._prepare(node, item_format, history, compactor) == (5120, [*results[-3:], inserted])

        node.report_usage(5600, 40)
        history.append(assistant("Refunds are down."))
        # The next turn, in the same process or after the session was reopened.
        history.append(user("second question"))
        assert await self._prepare(node, item_format, history) == (5640, [history[-1]])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("item_format", ["responses", "anthropic"])
    async def test_a_reply_without_usage_does_not_hide_the_results_before_it(self, item_format):
        """An interrupted reply and a stop marker are stored as assistant text.

        No usage covers them, so the tool results before them are still new.
        """
        user, assistant, tool_turn = self.FORMATS[item_format]
        node = _FakeNode(context_length=100_000)
        history = [user("question")]
        await self._prepare(node, item_format, history)
        node.report_usage(5000, 120)
        results = tool_turn(["c1"])
        history += [*results, assistant("[Turn interrupted before completion]"), user("continue")]
        assert await self._prepare(node, item_format, history) == (5120, history[2:])

    @pytest.mark.asyncio
    async def test_a_pinned_insert_is_new_only_until_the_model_has_seen_it(self):
        node = _FakeNode(context_length=100_000)
        compactor = MidTurnCompactor(node)
        raw = [_plain_user("question")]
        await compactor.rewrite_sdk_input(raw)
        node.report_usage(5000, 120)
        raw = raw + _responses_turn(["c1"])
        compactor.pin_insert(len(raw), _user("inserted"))
        view = await compactor.rewrite_sdk_input(raw)
        assert view[node.compact_mid_turn.await_args.kwargs["tail_start"] :] == [raw[-1], _user("inserted")]
        node.report_usage(5300, 60)
        raw = raw + _responses_turn(["c2"])
        view = await compactor.rewrite_sdk_input(raw)
        kwargs = node.compact_mid_turn.await_args.kwargs
        assert kwargs["base_tokens"] == 5360
        assert view[kwargs["tail_start"] :] == [raw[-1]]

    @pytest.mark.asyncio
    async def test_the_request_after_a_rewrite_is_estimated_then_measured_again(self):
        node = _FakeNode()
        node.script_major()
        compactor = MidTurnCompactor(node)
        raw = [_plain_user("question")]
        await compactor.rewrite_sdk_input(raw)
        node.report_usage(950, 20)
        raw = raw + _responses_turn(["c1"])
        await compactor.rewrite_sdk_input(raw)
        assert compactor.compactions == 1
        node.compact_mid_turn = AsyncMock(return_value={"mode": "noop", "success": True})

        # No usage arrived for the compacted request, so everything is estimated.
        raw = raw + _responses_turn(["c2"])
        view = await compactor.rewrite_sdk_input(raw)
        kwargs = node.compact_mid_turn.await_args.kwargs
        assert kwargs["base_tokens"] == estimate_tokens(view) + compactor._overhead_tokens()
        assert kwargs["tail_start"] == len(view)

        node.report_usage(300, 20)
        raw = raw + _responses_turn(["c3"])
        await compactor.rewrite_sdk_input(raw)
        kwargs = node.compact_mid_turn.await_args.kwargs
        assert kwargs["base_tokens"] == 320

    @pytest.mark.asyncio
    @pytest.mark.parametrize("usage", [(0, 0), (5000, 0), (0, 120)])
    async def test_incomplete_usage_falls_back_to_the_estimate(self, usage):
        node = _FakeNode(context_length=100_000)
        compactor = MidTurnCompactor(node, system_instruction="rules " * 100)
        compactor.set_request_context("rules " * 100, [{"name": "query", "description": "Run a query"}])
        history = [_user("question")]
        await self._prepare(node, "responses", history, compactor)
        node.report_usage(*usage)
        history += _responses_turn(["c1"])
        base, unseen = await self._prepare(node, "responses", history, compactor)
        assert unseen == []
        assert base == estimate_tokens(history) + compactor._overhead_tokens() > 300
        assert node.compact_mid_turn.await_args.kwargs["tools"] == [{"name": "query", "description": "Run a query"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,name", [("claude", "claude-sonnet-4-5"), ("deepseek", "deepseek-v4-flash"), ("openai", "gpt-6.3-astra")]
)
async def test_an_estimate_over_the_limit_reaches_compaction_and_is_then_sent(provider, name):
    from datus.configuration.agent_config import ModelConfig
    from datus.models.base import LLMBaseModel

    node = _FakeNode()
    node.model = LLMBaseModel.from_config(
        ModelConfig(type=provider, model=name, api_key="test", context_length=8192, max_tokens=1024)
    )
    raw = [{"role": "user", "content": "\N{CJK UNIFIED IDEOGRAPH-8868}" * 7000}]
    compactor = MidTurnCompactor(node)
    assert await compactor.rewrite_sdk_input(raw) == raw
    prepared = node.compact_mid_turn.await_args.kwargs
    assert prepared["base_tokens"] > node.model.request_capacity().input_limit()
