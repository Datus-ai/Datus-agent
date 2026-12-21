# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Tests for the read-only memory inheritance branch of ``_inject_memory_context``.

Built-in subagents (which own no memory of their own) launched via SubAgentTaskTool now
read their parent's MEMORY.md when ``inherited_memory(...)`` is active in the
contextvar. The injected block is read-only and must not contain the writable
"Save" instructions that the writable branch renders for ``chat`` / custom
subagents.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from datus.configuration.inherited_memory_overrides import inherited_memory
from datus.utils.memory_loader import MEMORY_BYTE_LIMIT, MEMORY_CONTEXT_BYTE_LIMIT, has_memory


def _write_chat_memory(real_agent_config, content: str) -> Path:
    """Seed a parent (chat) MEMORY.md inside the fixture project root."""
    workspace_root = Path(real_agent_config.project_root)
    chat_dir = workspace_root / ".datus" / "memory" / "chat"
    chat_dir.mkdir(parents=True, exist_ok=True)
    memory_file = chat_dir / "MEMORY.md"
    memory_file.write_bytes(content.encode("utf-8"))
    return memory_file


def _new_gen_sql_node(real_agent_config, *, is_subagent=True):
    from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
    from datus.configuration.node_type import NodeType

    return GenSQLAgenticNode(
        node_id="test_gen_sql_inherit",
        description="Test inherited memory for gen_sql",
        node_type=NodeType.TYPE_GEN_SQL,
        agent_config=real_agent_config,
        node_name="gen_sql",
        execution_mode="workflow",
        is_subagent=is_subagent,
    )


@pytest.mark.ci
class TestInheritedMemoryInjection:
    """Behavior of the new read-only inherited memory branch."""

    def test_builtin_with_inherited_memory_renders_readonly_block(self, real_agent_config, mock_llm_create):
        _write_chat_memory(
            real_agent_config,
            "## Profile\n- User prefers concise SQL comments.\n",
        )
        node = _new_gen_sql_node(real_agent_config)
        assert has_memory(node.get_node_name()) is False

        with inherited_memory("gen_sql", "chat"):
            prompt = node._inject_memory_context("BASE PROMPT")

        # Read-only header carries the originating agent name. The parent's
        # memory is inlined in full (single file, no topic-file path to render).
        assert "## Memory (read-only inheritance from chat)" in prompt
        # The seeded chat memory content shows up.
        assert "User prefers concise SQL comments." in prompt
        # Read-only branch must NOT include the writable "Save" instructions.
        assert "**Save**" not in prompt
        # Explicit read-only enforcement clause is present.
        assert "Read-only" in prompt
        assert "When asked only what is saved in memory" in prompt
        assert "answer that it is not in the inherited memory available to you" in prompt
        assert "Stop there unless the user asks you to investigate other sources." in prompt

    def test_builtin_without_inherited_returns_base_prompt(self, real_agent_config, mock_llm_create):
        node = _new_gen_sql_node(real_agent_config)
        assert has_memory(node.get_node_name()) is False

        # No contextvar push — current behavior preserved.
        prompt = node._inject_memory_context("BASE PROMPT")
        assert prompt == "BASE PROMPT"
        assert "## Memory" not in prompt

    def test_inherited_does_not_affect_chat_node(self, real_agent_config, mock_llm_create):
        """Pushing inherited override for gen_sql must not change chat's prompt."""
        from datus.agent.node.chat_agentic_node import ChatAgenticNode
        from datus.configuration.node_type import NodeType

        _write_chat_memory(real_agent_config, "## Profile\n- chat-only fact\n")

        chat = ChatAgenticNode(
            node_id="test_chat_unaffected",
            description="chat",
            node_type=NodeType.TYPE_CHAT,
            agent_config=real_agent_config,
        )
        assert has_memory(chat.get_node_name()) is True

        with inherited_memory("gen_sql", "chat"):
            prompt = chat._inject_memory_context("BASE PROMPT")

        # Chat renders its OWN writable memory block (Save/Don't save), not the
        # read-only branch.
        assert "## Memory" in prompt
        assert "**Save**" in prompt
        assert "read-only inheritance" not in prompt

    def test_empty_parent_memory_short_circuits(self, real_agent_config, mock_llm_create):
        """If the parent has no MEMORY.md (or it is empty), do not render the read-only block."""
        node = _new_gen_sql_node(real_agent_config)

        # Do NOT seed chat memory.
        with inherited_memory("gen_sql", "chat"):
            prompt = node._inject_memory_context("BASE PROMPT")

        assert prompt == "BASE PROMPT"
        assert "read-only inheritance" not in prompt

    @pytest.mark.parametrize("lf_bytes", [MEMORY_BYTE_LIMIT + 1, MEMORY_CONTEXT_BYTE_LIMIT])
    def test_writable_memory_up_to_prompt_cap_is_inlined_with_consolidation_warning(
        self, real_agent_config, mock_llm_create, lf_bytes
    ):
        tail = "- Last fact."
        head = "x" * (lf_bytes - len(tail) - 1)
        # A hand-edited CRLF file is sized as the memory tools see it (LF), so
        # the 25 KB boundary case is still inlined in full.
        _write_chat_memory(real_agent_config, head + "\r\n" + tail)
        node = _new_gen_sql_node(real_agent_config, is_subagent=False)
        node._prepare_turn_tools()

        with inherited_memory("gen_sql", "chat"):
            prompt = node._inject_memory_context("BASE PROMPT", override_node_name="chat")

        assert f"<memory>\n{head}\n{tail}\n</memory>" in prompt
        notice = prompt.split("</memory>", 1)[1]
        assert f"**Memory size warning:** MEMORY.md is {lf_bytes} UTF-8 bytes" in notice
        assert f"below {MEMORY_BYTE_LIMIT} bytes" in notice
        assert "edit_memory" in notice
        assert "Treat the excerpt as partial" not in notice

    def test_read_only_memory_over_soft_limit_omits_consolidation_advice(self, real_agent_config, mock_llm_create):
        _write_chat_memory(real_agent_config, "x" * MEMORY_BYTE_LIMIT + "\n- Last fact.")
        node = _new_gen_sql_node(real_agent_config)

        with inherited_memory("gen_sql", "chat"):
            prompt = node._inject_memory_context("BASE PROMPT")

        assert "- Last fact." in prompt
        # The sub-agent has no memory tools, so it must not be told to consolidate.
        assert "Memory size warning" not in prompt
        assert "edit_memory" not in prompt.split("</memory>", 1)[1]

    @pytest.mark.parametrize("override_owner", [None, "chat"], ids=["inherited", "writable"])
    def test_memory_exceeding_prompt_cap_shows_complete_lines_without_changing_the_file(
        self, real_agent_config, mock_llm_create, override_owner
    ):
        lines = [f"- fact {index:04d}: " + "y" * 80 for index in range(300)]
        content = "\n".join(lines)
        assert len(content.encode("utf-8")) > MEMORY_CONTEXT_BYTE_LIMIT
        path = _write_chat_memory(real_agent_config, content)
        node = _new_gen_sql_node(real_agent_config, is_subagent=override_owner is None)
        node._prepare_turn_tools()

        with inherited_memory("gen_sql", "chat"):
            prompt = node._inject_memory_context("BASE PROMPT", override_node_name=override_owner)

        excerpt = prompt.split("<memory>\n", 1)[1].split("\n</memory>", 1)[0]
        visible = excerpt.split("\n")
        # Every visible line is a whole original line, in order: no entry is sliced.
        assert visible == lines[: len(visible)]
        assert len(excerpt.encode("utf-8")) <= MEMORY_CONTEXT_BYTE_LIMIT
        assert lines[len(visible)] not in prompt
        notice = prompt.split("</memory>", 1)[1]
        assert "Treat the excerpt as partial" in notice
        assert path.read_bytes() == content.encode("utf-8")

    def test_explicit_override_node_name_takes_precedence(self, real_agent_config, mock_llm_create):
        from datus.agent.node.feedback_agentic_node import FeedbackAgenticNode

        _write_chat_memory(real_agent_config, "## Profile\n- shared fact\n")
        node = FeedbackAgenticNode(agent_config=real_agent_config, execution_mode="workflow")
        node._prepare_turn_tools()

        with inherited_memory("feedback", "other_agent"):
            prompt = node._inject_memory_context("BASE PROMPT", override_node_name="chat")

        assert "- shared fact" in prompt
        assert "**Save**" in prompt
        assert "read-only inheritance" not in prompt


@pytest.mark.ci
class TestMemoryToolMounting:
    """Main agents mount tools for their own memory. Sub-agents inherit prompt context."""

    def test_builtin_main_agent_mounts_memory_tool_bound_to_chat(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.configuration.node_type import NodeType

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_main_mount",
            description="gen_sql as main agent",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
            execution_mode="workflow",
        )
        node._ensure_memory_tool_in_tools()

        assert node.memory_func_tool.memory_node == "chat"
        tool_names = {t.name for t in node.tools}
        assert {"add_memory", "edit_memory", "read_memory"}.issubset(tool_names)

    def test_subagent_does_not_mount_memory_tool(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.configuration.node_type import NodeType

        node = GenSQLAgenticNode(
            node_id="test_gen_sql_sub_mount",
            description="gen_sql as sub-agent",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="gen_sql",
            execution_mode="workflow",
            is_subagent=True,
        )
        node._ensure_memory_tool_in_tools()

        assert node.memory_func_tool is None
        tool_names = {t.name for t in node.tools}
        assert "add_memory" not in tool_names
        assert "edit_memory" not in tool_names
        assert "read_memory" not in tool_names

    def test_custom_main_agent_mounts_memory_tool_bound_to_own_name(self, real_agent_config, mock_llm_create):
        from datus.agent.node.gen_sql_agentic_node import GenSQLAgenticNode
        from datus.configuration.node_type import NodeType

        node = GenSQLAgenticNode(
            node_id="test_custom_main_mount",
            description="custom agent as main",
            node_type=NodeType.TYPE_GEN_SQL,
            agent_config=real_agent_config,
            node_name="finance_agent",
            execution_mode="workflow",
        )
        node._ensure_memory_tool_in_tools()

        assert node.memory_func_tool.memory_node == "finance_agent"
