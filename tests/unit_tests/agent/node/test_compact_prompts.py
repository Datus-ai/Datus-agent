# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Unit tests for compact_prompts: j2 template rendering + continuation builder."""

import json

import pytest

from datus.agent.node.compact_prompts import build_continuation_message, render_major_compact_prompt


class TestRenderMajorCompactPrompt:
    def test_renders_sections_1_through_8(self):
        prompt = render_major_compact_prompt(node_role="chat")
        # All eight summary sections must appear by their numbered header.
        for i in (1, 2, 3, 4, 5, 6, 7, 8):
            assert f"## {i}." in prompt, f"missing section {i}"

    def test_omits_recovery_pointer_section(self):
        # Recovery pointers are appended by the host, not the LLM, so the
        # prompt must not invite the model to produce them. Otherwise the
        # model echoes the directory + enumerates archive files (~5k chars
        # of noise observed in production sessions).
        prompt = render_major_compact_prompt(node_role="chat")
        assert "## 9." not in prompt
        assert "Recovery pointers" not in prompt
        assert "archive_dir" not in prompt

    def test_explicit_constraint_against_recovery_pointers(self):
        prompt = render_major_compact_prompt(node_role="chat")
        assert "appended by the host" in prompt

    def test_substitutes_node_role(self):
        prompt = render_major_compact_prompt(node_role="gen_visual_report")
        assert "`gen_visual_report`" in prompt

    def test_no_tools_constraint_present(self):
        prompt = render_major_compact_prompt(node_role="chat")
        assert "TEXT ONLY" in prompt
        assert "tool calls will be rejected" in prompt.lower()

    def test_custom_instructions_appear_when_provided(self):
        prompt = render_major_compact_prompt(
            node_role="chat",
            custom_instructions="Focus on SQL changes.",
        )
        assert "Additional instructions" in prompt
        assert "Focus on SQL changes." in prompt

    def test_custom_instructions_block_absent_by_default(self):
        prompt = render_major_compact_prompt(node_role="chat")
        assert "Additional instructions" not in prompt


class TestBuildContinuationMessage:
    def test_embeds_summary_verbatim(self):
        msg = build_continuation_message("SUMMARY_BODY", "/h.jsonl")
        assert "SUMMARY_BODY" in msg

    @pytest.mark.parametrize("refs", [[], [{"tool": "query_metrics", "result_id": "r", "offset": 5}]])
    def test_history_path_allows_targeted_lookup_without_inviting_full_reads(self, refs):
        path = "/path/a user's history.jsonl"
        msg = build_continuation_message("  Recap  ", path, refs)
        assert msg.startswith("Recap")
        assert json.dumps(path) in msg
        assert "continue" in msg.lower() and "summary" in msg.lower()
        assert "specific" in msg and "excerpts" in msg
        assert "entire archive" in msg
        assert "read_file(" not in msg

    @pytest.mark.parametrize("path", ["", "/history.jsonl"])
    def test_exact_result_references_prioritize_native_pagination(self, path):
        refs = [
            {"tool": "list_tables", "snapshot_id": "snap", "offset": 100},
            {"archive_path": "/old/result.jsonl", "read_with": "read_file"},
        ]
        msg = build_continuation_message("Recap", path, refs)
        block = msg.split("<tool_result_references>")[1].split("</tool_result_references>")[0]
        assert json.loads(block) == refs
        assert "recorded tool" in msg and "continuation arguments" in msg
        assert "specific" in msg and "excerpts" in msg
        assert ("Full session history" in msg) == bool(path)

    def test_strips_surrounding_whitespace_in_summary(self):
        msg = build_continuation_message("   trimmed   ", "h")
        # ``summary.strip()`` is applied; the raw whitespace shouldn't reach
        # the model as part of the visible body.
        assert "   trimmed   " not in msg
        assert "trimmed" in msg

    def test_no_archive_dir_in_message(self):
        # The archive directory was previously surfaced as a second recovery
        # pointer; the LLM mirrored it back and enumerated every archived
        # file. The host-appended pointer is now JSONL-only — anything that
        # needs an archived blob must be cited by name in the summary.
        msg = build_continuation_message("body", "/h.jsonl")
        assert "Archived tool I/O" not in msg
        assert "archive_dir" not in msg

    def test_empty_jsonl_path_drops_pointer(self):
        # When the JSONL dump failed there is no path to point at, so the
        # helper must emit the bare summary instead of a broken
        # ``read_file('')`` line.
        msg = build_continuation_message("body only", "")
        assert msg == "body only"
