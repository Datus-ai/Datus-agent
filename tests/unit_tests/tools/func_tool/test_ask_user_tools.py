# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unit tests for AskUserTool (batch questions)."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from datus.cli.execution_state import InteractionBroker
from datus.schemas.action_history import ActionStatus
from datus.tools.func_tool.ask_user_tools import AskUserTool


@pytest_asyncio.fixture
async def broker():
    b = InteractionBroker()
    yield b
    b.close()


@pytest_asyncio.fixture
async def tool(broker):
    return AskUserTool(broker=broker)


class TestAskUserToolValidation:
    """Validation tests for AskUserTool."""

    @pytest.mark.asyncio
    async def test_available_tools(self, tool):
        """The model-facing ask_user tool declares the same bounds as the tool."""
        tools = tool.available_tools()
        assert len(tools) == 1
        assert tools[0].name == "ask_user"
        questions = tools[0].params_json_schema["properties"]["questions"]
        assert questions["minItems"] == 1
        assert questions["maxItems"] == AskUserTool.MAX_QUESTIONS

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("questions", "rejected_fields"),
        [
            (
                [{"title": "Source", "options": [{"question": "Which source?", "title": "Sales"}]}],
                {"questions.0.question", "questions.0.options.0"},
            ),
            (
                [
                    {"question": "Which region?", "options": ["East", "West"]},
                    {"question": "Which source?", "options": [{"question": "Follow-up?", "options": ["A", "B"]}]},
                ],
                {"questions.1.options.0"},
            ),
            (
                [{"question": f"Question {index}?"} for index in range(11)],
                {"questions"},
            ),
        ],
        ids=["misplaced-question", "nested-option", "batch-too-large"],
    )
    async def test_registered_tool_returns_a_valid_retry_example(
        self, broker, tool, monkeypatch, questions, rejected_fields
    ):
        request = AsyncMock(return_value=[["1"]])
        monkeypatch.setattr(broker, "request", request)
        invoke = tool.available_tools()[0].on_invoke_tool

        result = await invoke(None, json.dumps({"questions": questions}))

        assert result["success"] == 0
        request.assert_not_awaited()
        assert rejected_fields <= {item["parameter"] for item in result["result"]["argument_errors"]}
        _, marker, example = result["error"].partition("Example JSON shape. ")
        assert marker == "Example JSON shape. "
        retry = await invoke(None, example)

        assert retry["success"] == 1
        request.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_empty_list_rejected(self, tool):
        """Empty questions list returns error."""
        result = await tool.ask_user(questions=[])
        assert result.success == 0
        assert "non-empty" in result.error.lower()

    @pytest.mark.asyncio
    async def test_non_list_rejected(self, tool):
        """Non-list questions returns error."""
        result = await tool.ask_user(questions="not a list")
        assert result.success == 0
        assert "non-empty" in result.error.lower()

    @pytest.mark.asyncio
    async def test_json_string_coerced_to_list(self, broker, tool):
        """JSON string containing a list of questions is auto-parsed."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    await broker.submit(pending.action_id, [["1"]])
                    return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(simulate_user())
        # Pass questions as a JSON string (LLM double-serialization)
        questions_str = json.dumps([{"question": "Continue?", "options": ["Yes", "No"]}])
        result = await tool.ask_user(questions=questions_str)
        await task

        assert result.success == 1
        answers = json.loads(result.result)
        assert answers[0]["answer"] == "Yes"

    @pytest.mark.asyncio
    async def test_json_string_non_list_rejected(self, tool):
        """JSON string that parses to a non-list (e.g. dict) is rejected."""
        questions_str = json.dumps({"question": "Not a list"})
        result = await tool.ask_user(questions=questions_str)
        assert result.success == 0
        assert "non-empty" in result.error.lower()

    @pytest.mark.asyncio
    async def test_none_rejected(self, tool):
        """None questions returns error."""
        result = await tool.ask_user(questions=None)
        assert result.success == 0

    @pytest.mark.asyncio
    async def test_non_dict_question_rejected(self, tool):
        """Non-dict question item returns error."""
        result = await tool.ask_user(questions=["not a dict"])
        assert result.success == 0
        assert "must be a dict" in result.error

    @pytest.mark.asyncio
    async def test_empty_question_text_rejected(self, tool):
        """Empty question text returns error."""
        result = await tool.ask_user(questions=[{"question": ""}])
        assert result.success == 0
        assert "must not be empty" in result.error

    @pytest.mark.asyncio
    async def test_whitespace_question_rejected(self, tool):
        """Whitespace-only question text returns error."""
        result = await tool.ask_user(questions=[{"question": "   "}])
        assert result.success == 0
        assert "must not be empty" in result.error

    @pytest.mark.asyncio
    async def test_empty_options_treated_as_free_text(self, broker, tool):
        """Empty options list is treated as free-text (same as None)."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    await broker.submit(pending.action_id, [["my answer"]])
                    return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(simulate_user())
        result = await tool.ask_user(questions=[{"question": "Time range?", "options": []}])
        await task

        assert result.success == 1
        answers = json.loads(result.result)
        assert answers[0]["answer"] == "my answer"

    @pytest.mark.asyncio
    async def test_too_few_options_rejected(self, tool):
        """Less than 2 options returns error."""
        result = await tool.ask_user(questions=[{"question": "Pick one?", "options": ["only"]}])
        assert result.success == 0
        assert "2-10" in result.error

    @pytest.mark.asyncio
    async def test_too_many_options_rejected(self, tool):
        """More than 10 options returns error."""
        opts = [chr(ord("a") + i) for i in range(11)]  # 11 options
        result = await tool.ask_user(questions=[{"question": "Pick one?", "options": opts}])
        assert result.success == 0
        assert "2-10" in result.error

    @pytest.mark.asyncio
    async def test_too_many_questions_rejected(self, tool):
        """More than MAX_QUESTIONS returns error."""
        questions = [{"question": f"Q{i}?"} for i in range(AskUserTool.MAX_QUESTIONS + 1)]
        result = await tool.ask_user(questions=questions)
        assert result.success == 0
        assert "at most" in result.error

    @pytest.mark.asyncio
    async def test_empty_option_string_rejected(self, tool):
        """Options containing empty/whitespace-only strings return error."""
        result = await tool.ask_user(questions=[{"question": "Pick?", "options": ["valid", "   "]}])
        assert result.success == 0
        assert "non-empty strings" in result.error

    @pytest.mark.asyncio
    async def test_question_item_objects_accepted(self, tool):
        """QuestionItem Pydantic objects are accepted directly."""
        from datus.tools.func_tool.ask_user_tools import QuestionItem

        result = await tool.ask_user(questions=[QuestionItem(question="", options=["A", "B"])])
        assert result.success == 0
        assert "must not be empty" in result.error

    @pytest.mark.asyncio
    async def test_options_not_list_rejected(self, tool):
        """Non-list options returns error."""
        result = await tool.ask_user(questions=[{"question": "Pick?", "options": "not a list"}])
        assert result.success == 0
        assert "must be a list" in result.error


class TestAskUserToolSingleQuestion:
    """Tests for single-question batch (questions list of length 1)."""

    @pytest.mark.asyncio
    async def test_single_question_with_options(self, broker, tool):
        """Single question with options: user picks option, answer resolved."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    # Submit answer as List[List[str]] — choice key "2" = PostgreSQL
                    await broker.submit(pending.action_id, [["2"]])
                    return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(simulate_user())
        result = await tool.ask_user(
            questions=[{"question": "Which DB?", "options": ["MySQL", "PostgreSQL", "SQLite"]}]
        )
        await task

        assert result.success == 1
        answers = json.loads(result.result)
        assert len(answers) == 1
        assert answers[0]["answer"] == "PostgreSQL"
        assert answers[0]["question"] == "Which DB?"

    @pytest.mark.asyncio
    async def test_single_question_free_text(self, broker, tool):
        """Single question without options: user types free text."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    await broker.submit(pending.action_id, [["my_table"]])
                    return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(simulate_user())
        result = await tool.ask_user(questions=[{"question": "What table name?"}])
        await task

        assert result.success == 1
        answers = json.loads(result.result)
        assert len(answers) == 1
        assert answers[0]["answer"] == "my_table"


class TestAskUserToolBatch:
    """Tests for multi-question batch."""

    @pytest.mark.asyncio
    async def test_batch_questions(self, broker, tool):
        """Multiple questions: all answers returned together."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    # Submit as List[List[str]] — one inner list per question
                    await broker.submit(pending.action_id, [["1"], ["2"], ["user_id > 1000"]])
                    return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(simulate_user())
        result = await tool.ask_user(
            questions=[
                {"question": "Which DB?", "options": ["MySQL", "PostgreSQL", "SQLite"]},
                {"question": "Time range?", "options": ["Last 7 days", "Last 30 days"]},
                {"question": "Filter conditions?"},
            ]
        )
        await task

        assert result.success == 1
        answers = json.loads(result.result)
        assert len(answers) == 3
        assert answers[0]["answer"] == "MySQL"
        assert answers[1]["answer"] == "Last 30 days"
        assert answers[2]["answer"] == "user_id > 1000"

    @pytest.mark.asyncio
    async def test_batch_broker_sends_request_batch_action_type(self, broker, tool):
        """Batch request uses 'request_batch' action_type in the broker."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    await broker.submit(pending.action_id, [["1"], ["1"]])
                    return
                await asyncio.sleep(0.01)

        # Also consume the queue to check action_type
        actions = []

        async def consume_queue():
            async for action in broker.fetch():
                actions.append(action)

        consumer = asyncio.create_task(consume_queue())
        simulate = asyncio.create_task(simulate_user())

        result = await tool.ask_user(
            questions=[
                {"question": "Q1?", "options": ["A", "B"]},
                {"question": "Q2?", "options": ["C", "D"]},
            ]
        )
        await simulate
        broker.close()
        await consumer

        assert result.success == 1
        # First action should be PROCESSING with request_batch
        processing_actions = [a for a in actions if a.status == ActionStatus.PROCESSING]
        assert len(processing_actions) >= 1
        assert processing_actions[0].action_type == "request_batch"
        # Check events are in input
        events_in_input = processing_actions[0].input.get("events", [])
        assert len(events_in_input) == 2


class TestAskUserToolEdgeCases:
    """Edge case tests."""

    @pytest.mark.asyncio
    async def test_cancelled_interaction(self, broker, tool):
        """Broker close while waiting returns cancellation error."""

        async def close_broker():
            await asyncio.sleep(0.05)
            broker.close()

        task = asyncio.create_task(close_broker())
        result = await tool.ask_user(questions=[{"question": "Will be cancelled?", "options": ["Yes", "No"]}])
        await task

        assert result.success == 0
        assert "cancel" in result.error.lower()

    @pytest.mark.asyncio
    async def test_unexpected_exception_returns_error(self):
        """When broker.request raises an unexpected exception, return error."""
        broker = InteractionBroker()
        tool = AskUserTool(broker=broker)
        broker.reset_queue()

        async def broken_request(*args, **kwargs):
            raise RuntimeError("something broke")

        tool._broker.request = broken_request

        result = await tool.ask_user(questions=[{"question": "Test?", "options": ["A", "B"]}])
        assert result.success == 0
        assert "something broke" in result.error

    def test_set_tool_context(self):
        """set_tool_context stores context on the tool."""
        broker = InteractionBroker()
        tool = AskUserTool(broker=broker)
        assert tool._tool_context is None
        tool.set_tool_context({"run_id": "abc"})
        assert tool._tool_context == {"run_id": "abc"}

    @pytest.mark.asyncio
    async def test_free_text_answer(self, broker, tool):
        """When broker returns free-text answer as List[List[str]], answer is extracted correctly."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    await broker.submit(pending.action_id, [["plain text answer"]])
                    return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(simulate_user())
        result = await tool.ask_user(questions=[{"question": "What?"}])
        await task

        assert result.success == 1
        answers = json.loads(result.result)
        assert answers[0]["answer"] == "plain text answer"

    @pytest.mark.asyncio
    async def test_single_answer_extracted_correctly(self, broker, tool):
        """When broker returns single answer as List[List[str]], answer is extracted correctly."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    await broker.submit(pending.action_id, [["direct answer"]])
                    return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(simulate_user())
        result = await tool.ask_user(questions=[{"question": "What?"}])
        await task

        assert result.success == 1
        answers = json.loads(result.result)
        assert answers[0]["answer"] == "direct answer"

    @pytest.mark.asyncio
    async def test_answer_count_mismatch_multi_question(self, broker, tool):
        """When answer count does not match question count, return error."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    # Submit only 1 answer for 2 questions
                    await broker.submit(pending.action_id, [["1"]])
                    return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(simulate_user())
        result = await tool.ask_user(
            questions=[
                {"question": "Q1?", "options": ["A", "B"]},
                {"question": "Q2?", "options": ["C", "D"]},
            ]
        )
        await task

        assert result.success == 0
        assert "mismatch" in result.error.lower()

    @pytest.mark.asyncio
    async def test_answer_count_mismatch_rejected(self, broker, tool):
        """When answer count doesn't match question count, return error."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    # Submit 3 answers for 2 questions
                    await broker.submit(pending.action_id, [["1"], ["1"], ["extra"]])
                    return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(simulate_user())
        result = await tool.ask_user(
            questions=[
                {"question": "Q1?", "options": ["A", "B"]},
                {"question": "Q2?", "options": ["C", "D"]},
            ]
        )
        await task

        assert result.success == 0
        assert "mismatch" in result.error.lower()

    @pytest.mark.asyncio
    async def test_empty_answer_list_rejected(self, broker, tool):
        """When collector returns empty answer list (interaction failure), return error."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    await broker.submit(pending.action_id, [])
                    return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(simulate_user())
        result = await tool.ask_user(questions=[{"question": "Will fail?"}])
        await task

        assert result.success == 0
        assert "mismatch" in result.error.lower()

    @pytest.mark.asyncio
    async def test_choice_key_resolved_to_display_value(self, broker, tool):
        """When user submits a choice key (e.g. '2'), it resolves to the display value."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    # Submit choice key as List[List[str]]
                    await broker.submit(pending.action_id, [["2"]])
                    return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(simulate_user())
        result = await tool.ask_user(
            questions=[{"question": "Which DB?", "options": ["MySQL", "PostgreSQL", "SQLite"]}]
        )
        await task

        assert result.success == 1
        answers = json.loads(result.result)
        assert answers[0]["answer"] == "PostgreSQL"


class TestAskUserToolMultiSelect:
    """Tests for multi_select answer resolution."""

    @pytest.mark.asyncio
    async def test_single_question_multi_select_list_keys(self, broker, tool):
        """Single question with multi_select: answer list of keys is resolved to display values."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    # Multi-select: inner list has multiple selected keys
                    await broker.submit(pending.action_id, [["1", "3"]])
                    return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(simulate_user())
        result = await tool.ask_user(
            questions=[{"question": "Select DBs?", "options": ["MySQL", "PostgreSQL", "SQLite"], "multi_select": True}]
        )
        await task

        assert result.success == 1
        answers = json.loads(result.result)
        assert len(answers) == 1
        # Keys "1" and "3" resolve to "MySQL" and "SQLite"
        assert answers[0]["answer"] == ["MySQL", "SQLite"]

    @pytest.mark.asyncio
    async def test_single_question_multi_select_empty(self, broker, tool):
        """Single question with multi_select: empty selection returns empty list."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    # Empty inner list = no selections
                    await broker.submit(pending.action_id, [[]])
                    return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(simulate_user())
        result = await tool.ask_user(
            questions=[{"question": "Select DBs?", "options": ["MySQL", "PostgreSQL"], "multi_select": True}]
        )
        await task

        assert result.success == 1
        answers = json.loads(result.result)
        assert answers[0]["answer"] == []

    @pytest.mark.asyncio
    async def test_batch_multi_select_with_single_select(self, broker, tool):
        """Batch: mix of multi_select and single_select questions."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    # Q1 multi-select: inner list with multiple keys; Q2 single-select: inner list with one key
                    await broker.submit(pending.action_id, [["1", "2"], ["2"]])
                    return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(simulate_user())
        result = await tool.ask_user(
            questions=[
                {"question": "Select DBs?", "options": ["MySQL", "PostgreSQL", "SQLite"], "multi_select": True},
                {"question": "Primary?", "options": ["MySQL", "PostgreSQL", "SQLite"]},
            ]
        )
        await task

        assert result.success == 1
        answers = json.loads(result.result)
        assert len(answers) == 2
        assert answers[0]["answer"] == ["MySQL", "PostgreSQL"]
        assert answers[1]["answer"] == "PostgreSQL"

    @pytest.mark.asyncio
    async def test_single_question_multi_select_multiple_keys(self, broker, tool):
        """Single question multi_select with multiple keys in inner list."""

        async def simulate_user():
            for _ in range(50):
                if broker.has_pending:
                    pending = list(broker._pending.values())[0]
                    # Multi-select: inner list with keys "1" and "3"
                    await broker.submit(pending.action_id, [["1", "3"]])
                    return
                await asyncio.sleep(0.01)

        task = asyncio.create_task(simulate_user())
        result = await tool.ask_user(
            questions=[{"question": "Select DBs?", "options": ["MySQL", "PostgreSQL", "SQLite"], "multi_select": True}]
        )
        await task

        assert result.success == 1
        answers = json.loads(result.result)
        assert answers[0]["answer"] == ["MySQL", "SQLite"]
