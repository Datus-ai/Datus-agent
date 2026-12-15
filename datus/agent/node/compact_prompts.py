# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Prompt helpers for the major compact pass.

Two responsibilities:

1. Render the structured summary prompt from a versioned j2 template
   (``compact_major_1.0.j2``) so the wording can be tuned without touching
   Python.
2. Append a single JSONL recovery pointer to the LLM's summary. The pointer
   is added by host code rather than asked of the LLM so the model cannot
   re-enumerate archive files or echo prompt scaffolding into the message.
"""

from __future__ import annotations

from typing import Optional

from datus.prompts.prompt_manager import get_prompt_manager
from datus.utils.message_utils import COMPACT_RESUME_MARKER, is_compact_resume_text

_TEMPLATE_NAME = "compact_major"
_TEMPLATE_VERSION = "1.0"

#: Prefix of the resume instruction appended after a mid-turn compaction.
MID_TURN_RESUME_PREFIX = COMPACT_RESUME_MARKER

#: Extra steering for the summary when it is produced in the middle of a turn:
#: the model resumes from it immediately, without a fresh user message.
MID_TURN_SUMMARY_INSTRUCTIONS = (
    "This summary is produced in the middle of a task: the agent resumes from it immediately, "
    "without any new user message. Be exact about the step that was in flight, the result of the "
    "most recent tool call, and the very next action to take."
)


def build_mid_turn_resume_message() -> str:
    """The user-role instruction that closes a mid-turn compaction view.

    Ends the rewritten history on a ``user`` turn so the model keeps working
    rather than replying to the summary, and tells it not to re-ask or
    acknowledge the compaction.
    """
    return (
        f"{MID_TURN_RESUME_PREFIX} The conversation above was compacted while you were working. "
        "Continue the task from the summary exactly where it left off: do not ask the user to "
        "confirm, do not repeat completed work, and do not mention the compaction."
    )


def is_mid_turn_resume_text(text: str) -> bool:
    """Whether ``text`` is a resume instruction produced by an earlier compaction."""
    return is_compact_resume_text(text)


def render_major_compact_prompt(
    node_role: str,
    custom_instructions: Optional[str] = None,
) -> str:
    """Render the major-compact summarization prompt.

    Args:
        node_role: Name of the AgenticNode driving this session — surfaces in
            the prompt so the model maintains its node identity.
        custom_instructions: Optional extra steering appended after the
            constraints section. ``None`` or empty skips the block.
    """
    return get_prompt_manager().render_template(
        _TEMPLATE_NAME,
        _TEMPLATE_VERSION,
        node_role=node_role,
        custom_instructions=custom_instructions or "",
    )


def build_continuation_message(
    summary: str, history_jsonl_path: str, result_references: Optional[list[dict]] = None
) -> str:
    """Append the JSONL recovery pointer to the LLM summary.

    The pointer is appended verbatim rather than asked of the LLM so that
    (a) the model cannot enumerate individual archive files and inflate the
    summary, and (b) the path round-trip stays deterministic. The output is
    a plain markdown string suitable for an ``output_text`` assistant block.
    """
    if not history_jsonl_path and not result_references:
        return summary.strip()

    from datus.utils.tool_result_store import RESULT_REFERENCES_CLOSE, RESULT_REFERENCES_OPEN, json_text

    body = (
        summary.strip() + "\n\n---\nContinue the current request directly from the summary and retained user messages. "
        "Follow the latest user corrections and avoid repeating completed work."
    )
    if result_references:
        body += (
            "\nIf you need more pages, use the recorded tool and its exact continuation arguments.\n"
            + RESULT_REFERENCES_OPEN
            + "\n"
            + json_text(result_references)
            + "\n"
            + RESULT_REFERENCES_CLOSE
        )
    body += (
        "\nOnly if a specific missing detail blocks the next step, search the relevant archive for it. "
        "Retrieve only the necessary excerpts and stop when you find the detail. "
        "Do not load the entire archive, even in chunks."
    )
    if history_jsonl_path:
        body += f"\nFull session history (JSONL): {json_text(history_jsonl_path)}"
    return body
