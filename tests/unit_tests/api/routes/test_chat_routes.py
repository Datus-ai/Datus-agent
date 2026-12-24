# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unit tests for datus/api/routes/chat_routes.py — submit_user_interaction endpoint."""

import json
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from datus.api.auth.context import AppContext
from datus.api.models.base_models import Result
from datus.api.models.chat_models import ToolResult, ToolResultInput
from datus.api.models.cli_models import (
    ChatHistoryData,
    ChatSessionData,
    SSEEndData,
    SSEEvent,
    SSESessionData,
    StreamChatInput,
    UserInteractionInput,
)
from datus.api.routes.chat_routes import (
    _FUSE_IO_TIMEOUT,
    _is_valid_subagent_id,
    delete_session,
    get_chat_history,
    list_sessions,
    stream_chat,
    submit_tool_result,
    submit_user_interaction,
)
from datus.tools.proxy.tool_result_channel import ToolResultChannel
from datus.utils.exceptions import DatusException, ErrorCode


def _http_request():
    request = MagicMock()
    request.app.state.chat_tool_provider = None
    return request


async def _timeout_wait_for(awaitable, timeout):
    """Async stub for asyncio.wait_for that closes the awaitable before raising TimeoutError."""
    if hasattr(awaitable, "close"):
        awaitable.close()
    raise TimeoutError


def _mock_svc(task=None):
    """Build a mock DatusService with task_manager."""
    svc = MagicMock()
    svc.task_manager.get_task.return_value = task
    svc.task_manager._max_completed_bytes = None
    return svc


def _mock_task(broker_submit_return=True):
    """Build a mock task with node and interaction_broker."""
    task = MagicMock()
    task.user_id = None
    task.node.interaction_broker = AsyncMock()
    task.node.interaction_broker.submit = AsyncMock(return_value=broker_submit_return)
    return task


class TestSubmitUserInteractionConversion:
    """``submit_user_interaction`` forwards ``List[List[str]]`` to the broker unchanged.

    ``InteractionBroker.submit`` takes ``List[List[str]]`` directly — one inner
    list per question — so the route handler just passes ``request.input``
    through without reshaping it.
    """

    @pytest.mark.asyncio
    async def test_single_question_single_select(self):
        """input=[['2']] is forwarded to the broker verbatim."""
        task = _mock_task()
        svc = _mock_svc(task=task)
        request = UserInteractionInput(session_id="s1", interaction_key="k1", input=[["2"]])

        result = await submit_user_interaction(request, svc, AppContext())

        task.node.interaction_broker.submit.assert_called_once_with("k1", [["2"]])
        assert result.success is True

    @pytest.mark.asyncio
    async def test_single_question_multi_select(self):
        """input=[['1','3']] is forwarded to the broker verbatim."""
        task = _mock_task()
        svc = _mock_svc(task=task)
        request = UserInteractionInput(session_id="s1", interaction_key="k1", input=[["1", "3"]])

        result = await submit_user_interaction(request, svc, AppContext())

        task.node.interaction_broker.submit.assert_called_once_with("k1", [["1", "3"]])
        assert result.success is True

    @pytest.mark.asyncio
    async def test_batch_mixed(self):
        """input=[['2'], ['1','3']] is forwarded to the broker verbatim."""
        task = _mock_task()
        svc = _mock_svc(task=task)
        request = UserInteractionInput(session_id="s1", interaction_key="k1", input=[["2"], ["1", "3"]])

        result = await submit_user_interaction(request, svc, AppContext())

        task.node.interaction_broker.submit.assert_called_once_with("k1", [["2"], ["1", "3"]])
        assert result.success is True

    @pytest.mark.asyncio
    async def test_batch_all_single_select(self):
        """input=[['a'], ['b']] is forwarded to the broker verbatim."""
        task = _mock_task()
        svc = _mock_svc(task=task)
        request = UserInteractionInput(session_id="s1", interaction_key="k1", input=[["a"], ["b"]])

        await submit_user_interaction(request, svc, AppContext())

        task.node.interaction_broker.submit.assert_called_once_with("k1", [["a"], ["b"]])

    @pytest.mark.asyncio
    async def test_session_not_found(self):
        """Returns error when task is not found."""
        svc = _mock_svc(task=None)
        request = UserInteractionInput(session_id="s1", interaction_key="k1", input=[["1"]])

        result = await submit_user_interaction(request, svc, AppContext())

        assert result.success is False
        assert result.errorCode == "SESSION_NOT_FOUND"

    @pytest.mark.asyncio
    async def test_broker_not_found(self):
        """Returns error when broker is None."""
        task = _mock_task()
        task.node.interaction_broker = None
        svc = _mock_svc(task=task)
        request = UserInteractionInput(session_id="s1", interaction_key="k1", input=[["1"]])

        result = await submit_user_interaction(request, svc, AppContext())

        assert result.success is False
        assert result.errorCode == "BROKER_NOT_FOUND"

    @pytest.mark.asyncio
    async def test_unknown_interaction_key(self):
        """A key the broker no longer holds reports INTERACTION_NOT_FOUND, not a bare failure."""
        task = _mock_task(broker_submit_return=False)
        task.node.interaction_broker.is_pending = MagicMock(return_value=False)
        svc = _mock_svc(task=task)
        request = UserInteractionInput(session_id="s1", interaction_key="k1", input=[["1"]])

        result = await submit_user_interaction(request, svc, AppContext())

        task.node.interaction_broker.is_pending.assert_called_once_with("k1")
        assert result.success is False
        assert result.errorCode == "INTERACTION_NOT_FOUND"
        assert result.errorMessage == "This question is no longer waiting for an answer"
        assert result.data == {"interaction_key": "k1", "submitted": False}

    @pytest.mark.asyncio
    async def test_rejected_answer_for_pending_key(self):
        """A still-pending key whose answer the broker rejects reports INVALID_INPUT."""
        task = _mock_task(broker_submit_return=False)
        task.node.interaction_broker.is_pending = MagicMock(return_value=True)
        svc = _mock_svc(task=task)
        request = UserInteractionInput(session_id="s1", interaction_key="k1", input=[["9"]])

        result = await submit_user_interaction(request, svc, AppContext())

        assert result.success is False
        assert result.errorCode == "INVALID_INPUT"
        assert result.errorMessage == "Answer does not match the question's options"
        assert result.data == {"interaction_key": "k1", "submitted": False}

    @pytest.mark.asyncio
    async def test_interaction_cannot_be_answered_by_another_user(self):
        task = _mock_task()
        task.user_id = "owner"
        request = UserInteractionInput(session_id="s1", interaction_key="k1", input=[["y"]])

        result = await submit_user_interaction(request, _mock_svc(task), AppContext(user_id="other"))

        assert result.errorCode == "SESSION_NOT_FOUND"
        task.node.interaction_broker.submit.assert_not_awaited()


def _mock_svc_with_nodes(agentic_nodes=None):
    svc = MagicMock()
    svc.agent_config.agentic_nodes = agentic_nodes or {}
    return svc


class TestIsValidSubagentId:
    """Tests for the _is_valid_subagent_id helper used by stream_chat's 404 gate."""

    def test_builtin_subagent(self):
        svc = _mock_svc_with_nodes()
        assert _is_valid_subagent_id(svc, "gen_sql") is True

    def test_extra_builtin_feedback(self):
        """feedback is dispatched by _create_node but not in BUILTIN_SUBAGENTS."""
        svc = _mock_svc_with_nodes()
        assert _is_valid_subagent_id(svc, "feedback") is True

    def test_semantic_modeling_is_builtin(self):
        svc = _mock_svc_with_nodes()
        assert _is_valid_subagent_id(svc, "semantic_modeling") is True

    def test_custom_node_by_name(self):
        svc = _mock_svc_with_nodes({"my_custom_agent": {"id": "uuid-1", "model": "deepseek"}})
        assert _is_valid_subagent_id(svc, "my_custom_agent") is True

    def test_custom_node_by_uuid(self):
        """Custom sub-agents may be looked up by the original UUID stored under 'id'."""
        svc = _mock_svc_with_nodes({"my_custom_agent": {"id": "uuid-abc", "model": "deepseek"}})
        assert _is_valid_subagent_id(svc, "uuid-abc") is True

    def test_unknown_id_returns_false(self):
        svc = _mock_svc_with_nodes({"existing_agent": {"id": "uuid-1"}})
        assert _is_valid_subagent_id(svc, "nonexistent_xyz") is False

    def test_agentic_nodes_missing_attribute(self):
        """Missing ``agent_config.agentic_nodes`` falls through gracefully."""
        svc = MagicMock()
        svc.agent_config = MagicMock(spec=[])  # no agentic_nodes attribute
        assert _is_valid_subagent_id(svc, "nonexistent") is False

    def test_non_dict_node_entry_is_skipped(self):
        """Non-dict entries in ``agentic_nodes`` are ignored during UUID lookup."""
        svc = _mock_svc_with_nodes({"some_agent": "not_a_dict_value"})
        assert _is_valid_subagent_id(svc, "not_a_dict_value") is False


class TestStreamChat404Gate:
    """Tests for the stream_chat 404 gate on invalid subagent_id."""

    @pytest.mark.asyncio
    async def test_invalid_subagent_raises_404(self):
        svc = _mock_svc_with_nodes()
        ctx = MagicMock()
        request = StreamChatInput(message="hi", subagent_id="nonexistent_xyz")

        with pytest.raises(HTTPException) as exc_info:
            await stream_chat(request, svc, ctx, _http_request())

        assert exc_info.value.status_code == 404
        assert "nonexistent_xyz" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_semantic_modeling_streams(self):
        svc = _mock_svc_with_nodes()
        svc.chat.stream_chat = MagicMock(return_value=AsyncMock().__aiter__())
        ctx = MagicMock(user_id="u1")
        request = StreamChatInput(message="/build-kb", subagent_id="semantic_modeling")

        response = await stream_chat(request, svc, ctx, _http_request())

        assert isinstance(response, StreamingResponse)
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_none_subagent_bypasses_gate(self):
        """Without a subagent_id the 404 gate is skipped — default routing handles it."""
        svc = _mock_svc_with_nodes()
        svc.chat.stream_chat = MagicMock(return_value=AsyncMock().__aiter__())
        ctx = MagicMock(user_id="u1")
        request = StreamChatInput(message="hi", subagent_id=None)

        response = await stream_chat(request, svc, ctx, _http_request())

        assert isinstance(response, StreamingResponse)
        assert response.status_code == 200
        assert response.media_type == "text/event-stream"


class TestStreamChatPolicyContextPreCheck:
    """Active policy runtimes validate context before agent execution."""

    @pytest.mark.asyncio
    async def test_rejected_policy_context_returns_sse_error(self):
        svc = _mock_svc_with_nodes()
        svc.chat.stream_chat = MagicMock(side_effect=AssertionError("upstream invoked"))
        ctx = MagicMock(user_id=None)
        ctx.policy_context = {"row_filter": {"access_mode": "denied"}}
        request = StreamChatInput(message="hi")

        runtime = MagicMock()
        runtime.validate_context.return_value = MagicMock(allowed=False, reason="Policy context denies all data reads")
        with patch("datus.api.routes.chat_routes.PolicyRuntime", return_value=runtime):
            response = await stream_chat(request, svc, ctx, _http_request())

        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk.decode() if isinstance(chunk, bytes) else chunk)

        assert len(chunks) == 1
        assert "event: error" in chunks[0]
        payload = json.loads(
            next(line for line in chunks[0].splitlines() if line.startswith("data: "))[len("data: ") :]
        )
        assert payload["error_type"] == "POLICY_CONTEXT_REJECTED"
        assert "denies all data reads" in payload["error"]
        svc.chat.stream_chat.assert_not_called()

    @pytest.mark.asyncio
    async def test_policy_runtime_failure_returns_generic_sse_error(self):
        svc = _mock_svc_with_nodes()
        svc.chat.stream_chat = MagicMock(side_effect=AssertionError("upstream invoked"))
        ctx = MagicMock(user_id=None, policy_context={})
        request = StreamChatInput(message="hi")

        runtime = MagicMock()
        runtime.validate_context.side_effect = DatusException(
            ErrorCode.COMMON_CONFIG_ERROR,
            message="internal plugin path and policy details",
        )
        with (
            patch("datus.api.routes.chat_routes.PolicyRuntime", return_value=runtime),
            patch("datus.api.routes.chat_routes.logger.error") as log_error,
        ):
            response = await stream_chat(request, svc, ctx, _http_request())

        chunks = [chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator]
        payload = json.loads(
            next(line for line in chunks[0].splitlines() if line.startswith("data: "))[len("data: ") :]
        )
        assert payload["error_type"] == "POLICY_RUNTIME_ERROR"
        assert payload["error"] == "Policy validation failed."
        assert "internal plugin" not in chunks[0]
        log_error.assert_called_once_with(
            "Policy runtime validation failed: %s",
            ANY,
            exc_info=True,
        )
        svc.chat.stream_chat.assert_not_called()

    @pytest.mark.asyncio
    async def test_allowed_policy_context_reaches_service(self):
        async def empty_stream(*_args, **_kwargs):
            if False:
                yield

        svc = _mock_svc_with_nodes()
        svc.chat.stream_chat = MagicMock(return_value=empty_stream())
        ctx = MagicMock(user_id=None)
        ctx.policy_context = {"row_filter": {"access_mode": "scoped", "market_codes": ["MKT300"]}}
        request = StreamChatInput(message="hi")

        runtime = MagicMock()
        runtime.validate_context.return_value = MagicMock(allowed=True)
        with patch("datus.api.routes.chat_routes.PolicyRuntime", return_value=runtime):
            response = await stream_chat(request, svc, ctx, _http_request())
        async for _ in response.body_iterator:
            pass

        svc.chat.stream_chat.assert_called_once()
        assert svc.chat.stream_chat.call_args.kwargs["policy_context"] == ctx.policy_context

    @pytest.mark.asyncio
    async def test_no_active_policy_allows_empty_context(self):
        async def empty_stream(*_args, **_kwargs):
            if False:
                yield

        svc = _mock_svc_with_nodes()
        svc.chat.stream_chat = MagicMock(return_value=empty_stream())
        ctx = MagicMock(user_id=None)
        ctx.policy_context = {}
        request = StreamChatInput(message="hi")

        runtime = MagicMock()
        runtime.validate_context.return_value = MagicMock(allowed=True)
        with patch("datus.api.routes.chat_routes.PolicyRuntime", return_value=runtime):
            response = await stream_chat(request, svc, ctx, _http_request())
        async for _ in response.body_iterator:
            pass

        svc.chat.stream_chat.assert_called_once()
        assert svc.chat.stream_chat.call_args.kwargs["policy_context"] == {}

    @pytest.mark.asyncio
    async def test_user_id_is_not_merged_into_policy_context(self):
        svc = _mock_svc_with_nodes()
        svc.chat.stream_chat = MagicMock(side_effect=AssertionError("upstream invoked"))
        ctx = MagicMock(user_id="alice")
        ctx.policy_context = {}
        request = StreamChatInput(message="hi")

        runtime = MagicMock()
        runtime.validate_context.return_value = MagicMock(allowed=False, reason="missing policy context field")
        with patch("datus.api.routes.chat_routes.PolicyRuntime", return_value=runtime):
            response = await stream_chat(request, svc, ctx, _http_request())

        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk.decode() if isinstance(chunk, bytes) else chunk)

        payload = json.loads(
            next(line for line in chunks[0].splitlines() if line.startswith("data: "))[len("data: ") :]
        )
        assert payload["error_type"] == "POLICY_CONTEXT_REJECTED"
        assert "missing policy context field" in payload["error"]
        assert runtime.validate_context.call_args.args[0] == {}
        svc.chat.stream_chat.assert_not_called()


@pytest.mark.acceptance
class TestChatRouteAcceptance:
    """Deterministic Chat API entrance coverage for built-in subagent routing."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("request_limits", [{}, {"max_turns": 2}, {"max_turns": 100}])
    async def test_feedback_preserves_explicit_turn_limit(self, request_limits):
        """Feedback conversion preserves whether the caller supplied a limit."""
        from datus.api.models.cli_models import FeedbackChatInput
        from datus.api.routes.chat_routes import stream_chat_feedback

        async def fake_chat_stream(*args, **kwargs):
            yield SSEEvent(
                id=1,
                event="end",
                data=SSEEndData(session_id="feedback-limit", total_events=1, action_count=0, duration=0.01),
            )

        svc = _mock_svc_with_nodes()
        svc.chat.stream_chat = MagicMock(side_effect=fake_chat_stream)
        request = FeedbackChatInput(
            source_session_id="chat_session_source",
            reaction_emoji="thumbsup",
            reference_msg="A useful answer",
            **request_limits,
        )

        response = await stream_chat_feedback(request, svc, MagicMock(user_id="user-1"), MagicMock())
        chunks = [chunk async for chunk in response.body_iterator]

        forwarded = svc.chat.stream_chat.call_args.args[0]
        assert ("max_turns" in forwarded.model_fields_set) == ("max_turns" in request_limits)
        assert forwarded.max_turns == request.max_turns
        assert chunks

    @pytest.mark.asyncio
    async def test_stream_passes_the_current_apps_tool_binder_to_the_new_task(self):
        async def events():
            yield SSEEvent(id=1, event="session", data=SSESessionData(session_id="host-chat"))

        http_request = _http_request()
        binder = MagicMock()
        provider = AsyncMock(return_value=binder)
        http_request.app.state.chat_tool_provider = provider
        svc = _mock_svc_with_nodes()
        svc.chat.stream_chat = MagicMock(return_value=events())
        context = AppContext(user_id="user-1", project_id="project-1")
        request = StreamChatInput(message="Use a host tool")

        response = await stream_chat(request, svc, context, http_request)
        assert any("event: session" in chunk for chunk in [chunk async for chunk in response.body_iterator])

        provider.assert_awaited_once_with(http_request, context, request)
        assert svc.chat.stream_chat.call_args.kwargs["tool_binder"] is binder

    @pytest.mark.asyncio
    async def test_stream_chat_routes_gen_sql_to_service_sse(self):
        async def fake_chat_stream(*args, **kwargs):
            yield SSEEvent(id=1, event="session", data=SSESessionData(session_id="gen_sql_acceptance"))
            yield SSEEvent(
                id=2,
                event="end",
                data=SSEEndData(
                    session_id="gen_sql_acceptance",
                    total_events=2,
                    action_count=1,
                    duration=0.01,
                ),
            )

        svc = _mock_svc_with_nodes()
        svc.chat.stream_chat = MagicMock(return_value=fake_chat_stream())
        ctx = MagicMock(user_id="user-1")
        request = StreamChatInput(
            message="Generate SQL for school count",
            session_id="gen_sql_acceptance",
            subagent_id="gen_sql",
        )

        response = await stream_chat(request, svc, ctx, _http_request())
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk.decode() if isinstance(chunk, bytes) else chunk)

        body = "".join(chunks)
        assert response.media_type == "text/event-stream"
        assert "event: session" in body
        assert "event: end" in body
        svc.chat.stream_chat.assert_called_once()
        call_args = svc.chat.stream_chat.call_args
        assert call_args.args[0] is request
        assert call_args.kwargs["sub_agent_id"] == "gen_sql"
        assert call_args.kwargs["user_id"] == "user-1"

    @pytest.mark.asyncio
    async def test_valid_builtin_passes_gate(self):
        svc = _mock_svc_with_nodes()
        svc.chat.stream_chat = MagicMock(return_value=AsyncMock().__aiter__())
        ctx = MagicMock(user_id="u1")
        request = StreamChatInput(message="hi", subagent_id="gen_sql")

        response = await stream_chat(request, svc, ctx, _http_request())

        assert isinstance(response, StreamingResponse)
        assert response.status_code == 200
        assert response.media_type == "text/event-stream"


# ===========================================================================
# /api/v1/chat/insert — mid-run user-text injection
# ===========================================================================


class TestInsertMessageEndpoint:
    """Behavioural contract for the ``/insert`` endpoint.

    The endpoint is the API equivalent of typing in the TUI while the
    agent is streaming: it appends a free-text user message to the
    task-scoped pending-input queue, so the model sees it before its next
    LLM turn. The queue lives on the task (not the node) and is created
    up-front, so a message that arrives while the node is still starting
    up is still enqueued rather than lost.
    """

    @staticmethod
    def _make_request(message: str = "describe customers", session_id: str = "s1"):
        from datus.api.models.chat_models import InsertMessageInput

        return InsertMessageInput(session_id=session_id, message=message)

    @staticmethod
    def _make_task_with_queue(queue=None, status="running"):
        from datus.api.services.chat_task_manager import ChatTask
        from datus.cli.execution_state import PendingInputQueue

        task = ChatTask(session_id="s1", asyncio_task=None)
        task.status = status
        task.pending_input_queue = queue if queue is not None else PendingInputQueue()
        return task

    @pytest.mark.asyncio
    @pytest.mark.parametrize("close", ["closed", "finished", "replaced"])
    async def test_structured_insert_rechecks_original_task_after_resolution(self, monkeypatch, close):
        from datus.api.hooks import message_hooks
        from datus.api.models.chat_models import InsertMessageInput
        from datus.api.routes.chat_routes import insert_message

        task = self._make_task_with_queue()
        successor = self._make_task_with_queue()
        svc = _mock_svc(task=task)

        async def resolve(_request, parts):
            if close == "closed":
                task.accepting_inserts = False
            elif close == "finished":
                task.status = "completed"
            else:
                svc.task_manager.get_task.return_value = successor
            return "late", parts

        monkeypatch.setattr(message_hooks, "_resolver", resolve)
        request = InsertMessageInput(session_id="s1", messages=[{"type": "markdown", "payload": {"content": "late"}}])
        result = await insert_message(request, svc)
        assert not result.success and result.errorCode == "SESSION_NOT_RUNNING"
        assert task.pending_input_queue.snapshot() == successor.pending_input_queue.snapshot() == []

    @pytest.mark.asyncio
    async def test_full_queue_keeps_all_acknowledged_inserts(self):
        from datus.api.routes.chat_routes import insert_message

        task = self._make_task_with_queue()
        svc = _mock_svc(task=task)
        queue = task.pending_input_queue
        messages = [str(i) for i in range(queue.MAX_PENDING_ITEMS)]
        for count, message in enumerate(messages, start=1):
            result = await insert_message(self._make_request(message), svc)
            assert result.success is True and result.data.queued_count == count

        rejected = await insert_message(self._make_request("late"), svc)
        assert not rejected.success and rejected.errorCode == "QUEUE_FULL"
        assert len(task.message_contents) == len(messages)
        assert queue.drain() == messages
        retry = await insert_message(self._make_request("retry"), svc)
        assert retry.success is True and queue.snapshot() == ["retry"]

    @pytest.mark.asyncio
    async def test_push_success_returns_queued_count(self):
        from datus.api.routes.chat_routes import insert_message

        task = self._make_task_with_queue()
        svc = _mock_svc(task=task)

        result = await insert_message(self._make_request("hello"), svc)

        assert result.success is True
        assert result.data.session_id == "s1"
        assert result.data.queued_count == 1
        assert task.pending_input_queue.snapshot() == ["hello"]

    @pytest.mark.asyncio
    async def test_multiple_pushes_accumulate(self):
        from datus.api.routes.chat_routes import insert_message

        task = self._make_task_with_queue()
        svc = _mock_svc(task=task)

        await insert_message(self._make_request("first"), svc)
        result = await insert_message(self._make_request("second"), svc)

        assert result.success is True
        assert result.data.queued_count == 2
        assert task.pending_input_queue.snapshot() == ["first", "second"]

    @pytest.mark.asyncio
    async def test_missing_task_returns_session_not_running(self):
        from datus.api.routes.chat_routes import insert_message

        svc = _mock_svc(task=None)

        result = await insert_message(self._make_request("anything"), svc)

        assert result.success is False
        assert result.errorCode == "SESSION_NOT_RUNNING"

    @pytest.mark.asyncio
    async def test_completed_task_returns_session_not_running(self):
        """A finished task must not accept inserts — its run loop is gone and
        nothing would ever drain the queue."""
        from datus.api.routes.chat_routes import insert_message

        task = self._make_task_with_queue(status="completed")
        svc = _mock_svc(task=task)

        result = await insert_message(self._make_request("anything"), svc)

        assert result.success is False
        assert result.errorCode == "SESSION_NOT_RUNNING"

    @pytest.mark.asyncio
    async def test_node_still_starting_up_still_enqueues(self):
        """Race: /insert arrives before ``_run_loop`` built the node
        (``task.node is None``). The queue is task-scoped, so the message is
        still enqueued and the node drains it on the first turn."""
        from datus.api.routes.chat_routes import insert_message

        task = self._make_task_with_queue()
        task.node = None
        svc = _mock_svc(task=task)

        result = await insert_message(self._make_request("hello"), svc)

        assert result.success is True
        assert result.data.queued_count == 1
        assert task.pending_input_queue.snapshot() == ["hello"]

    @pytest.mark.asyncio
    async def test_whitespace_only_message_returns_invalid_input(self):
        from datus.api.routes.chat_routes import insert_message

        task = self._make_task_with_queue()
        svc = _mock_svc(task=task)

        result = await insert_message(self._make_request("   \t  "), svc)

        assert result.success is False
        assert result.errorCode == "INVALID_INPUT"
        # Queue untouched.
        assert len(task.pending_input_queue) == 0

    @pytest.mark.asyncio
    async def test_missing_queue_returns_queue_unavailable(self):
        """Defensive: the queue is somehow absent — surface a distinct error
        rather than silently pushing nowhere."""
        from datus.api.routes.chat_routes import insert_message

        task = self._make_task_with_queue()
        task.pending_input_queue = None
        svc = _mock_svc(task=task)

        result = await insert_message(self._make_request("hello"), svc)

        assert result.success is False
        assert result.errorCode == "QUEUE_UNAVAILABLE"

    @pytest.mark.asyncio
    async def test_message_is_stripped_before_push(self):
        from datus.api.routes.chat_routes import insert_message

        task = self._make_task_with_queue()
        svc = _mock_svc(task=task)

        await insert_message(self._make_request("  padded  "), svc)

        # Stripped form lands in the queue.
        assert task.pending_input_queue.snapshot() == ["padded"]


# ===========================================================================
# /api/v1/chat/sessions — list_sessions with FUSE timeout
# ===========================================================================


class TestListSessions:
    """list_sessions offloads the blocking call to a thread and handles FUSE timeout."""

    @pytest.mark.asyncio
    async def test_success_returns_service_result(self):
        svc = MagicMock()
        ctx = MagicMock()
        ctx.user_id = "user1"
        expected = Result[ChatSessionData](success=True, data=ChatSessionData(sessions=[], total_count=0))
        svc.chat.list_sessions.return_value = expected

        result = await list_sessions(svc, ctx, subagent_id=None, offset=0, limit=None)

        assert result.success is True
        assert result is expected
        svc.chat.list_sessions.assert_called_once_with(user_id="user1", subagent_id=None, offset=0, limit=None)

    @pytest.mark.asyncio
    async def test_timeout_returns_request_timeout_error(self):
        svc = MagicMock()
        ctx = MagicMock()
        ctx.user_id = "user1"

        with patch("datus.api.routes.chat_routes.asyncio.wait_for", side_effect=_timeout_wait_for) as mock_wf:
            result = await list_sessions(svc, ctx, subagent_id=None)

        assert result.success is False
        assert result.errorCode == "REQUEST_TIMEOUT"
        assert result.errorMessage == "Session list timed out"
        mock_wf.assert_called_once_with(ANY, timeout=_FUSE_IO_TIMEOUT)

    @pytest.mark.asyncio
    async def test_forwards_subagent_id_filter(self):
        svc = MagicMock()
        ctx = MagicMock()
        ctx.user_id = "user2"
        svc.chat.list_sessions.return_value = Result[ChatSessionData](
            success=True, data=ChatSessionData(sessions=[], total_count=0)
        )

        await list_sessions(svc, ctx, subagent_id="gen_sql", offset=0, limit=None)

        svc.chat.list_sessions.assert_called_once_with(user_id="user2", subagent_id="gen_sql", offset=0, limit=None)

    @pytest.mark.asyncio
    async def test_forwards_offset_and_limit(self):
        svc = MagicMock()
        ctx = MagicMock()
        ctx.user_id = "user3"
        svc.chat.list_sessions.return_value = Result[ChatSessionData](
            success=True, data=ChatSessionData(sessions=[], total_count=0)
        )

        await list_sessions(svc, ctx, subagent_id=None, offset=20, limit=10)

        svc.chat.list_sessions.assert_called_once_with(user_id="user3", subagent_id=None, offset=20, limit=10)

    @pytest.mark.asyncio
    async def test_timeout_result_type_is_result(self):
        svc = MagicMock()
        ctx = MagicMock()
        ctx.user_id = "u1"

        with patch("datus.api.routes.chat_routes.asyncio.wait_for", side_effect=_timeout_wait_for) as mock_wf:
            result = await list_sessions(svc, ctx, subagent_id=None)

        assert isinstance(result, Result)
        assert result.data is None
        mock_wf.assert_called_once_with(ANY, timeout=_FUSE_IO_TIMEOUT)


# ===========================================================================
# DELETE /api/v1/chat/sessions/{session_id} — delete_session with FUSE timeout
# ===========================================================================


class TestDeleteSession:
    """delete_session offloads the blocking call to a thread and handles FUSE timeout."""

    @pytest.mark.asyncio
    async def test_success_returns_service_result(self):
        svc = MagicMock()
        ctx = MagicMock()
        ctx.user_id = "user1"
        expected = Result[ChatSessionData](success=True, data=ChatSessionData(sessions=[], total_count=0))
        svc.chat.delete_session.return_value = expected

        result = await delete_session("session123", svc, ctx)

        assert result.success is True
        assert result is expected
        svc.chat.delete_session.assert_called_once_with("session123", user_id="user1")

    @pytest.mark.asyncio
    async def test_timeout_returns_request_timeout_error(self):
        svc = MagicMock()
        ctx = MagicMock()
        ctx.user_id = "user1"

        with patch("datus.api.routes.chat_routes.asyncio.wait_for", side_effect=_timeout_wait_for) as mock_wf:
            result = await delete_session("session123", svc, ctx)

        assert result.success is False
        assert result.errorCode == "REQUEST_TIMEOUT"
        assert result.errorMessage == "Session delete timed out"
        mock_wf.assert_called_once_with(ANY, timeout=_FUSE_IO_TIMEOUT)

    @pytest.mark.asyncio
    async def test_timeout_result_type_is_result(self):
        svc = MagicMock()
        ctx = MagicMock()
        ctx.user_id = "u1"

        with patch("datus.api.routes.chat_routes.asyncio.wait_for", side_effect=_timeout_wait_for) as mock_wf:
            result = await delete_session("sid", svc, ctx)

        assert isinstance(result, Result)
        assert result.data is None
        mock_wf.assert_called_once_with(ANY, timeout=_FUSE_IO_TIMEOUT)


# ===========================================================================
# GET /api/v1/chat/history — get_chat_history with FUSE timeout
# ===========================================================================


class TestGetChatHistory:
    """get_chat_history offloads the blocking call to a thread and handles FUSE timeout."""

    @pytest.mark.asyncio
    async def test_success_returns_service_result(self):
        svc = MagicMock()
        ctx = MagicMock()
        ctx.user_id = "user1"
        expected = Result[ChatHistoryData](success=True, data=ChatHistoryData(messages=[]))
        svc.chat.get_history.return_value = expected

        result = await get_chat_history(svc, ctx, session_id="sess1")

        assert result.success is True
        assert result is expected
        svc.chat.get_history.assert_called_once_with("sess1", user_id="user1")

    @pytest.mark.asyncio
    async def test_timeout_returns_request_timeout_error(self):
        svc = MagicMock()
        ctx = MagicMock()
        ctx.user_id = "user1"

        with patch("datus.api.routes.chat_routes.asyncio.wait_for", side_effect=_timeout_wait_for) as mock_wf:
            result = await get_chat_history(svc, ctx, session_id="sess1")

        assert result.success is False
        assert result.errorCode == "REQUEST_TIMEOUT"
        assert result.errorMessage == "History fetch timed out"
        mock_wf.assert_called_once_with(ANY, timeout=_FUSE_IO_TIMEOUT)

    @pytest.mark.asyncio
    async def test_timeout_result_type_is_result(self):
        svc = MagicMock()
        ctx = MagicMock()
        ctx.user_id = "u1"

        with patch("datus.api.routes.chat_routes.asyncio.wait_for", side_effect=_timeout_wait_for) as mock_wf:
            result = await get_chat_history(svc, ctx, session_id="s1")

        assert isinstance(result, Result)
        assert result.data is None
        mock_wf.assert_called_once_with(ANY, timeout=_FUSE_IO_TIMEOUT)


def _tool_result_input(call_id="call_1", session_id="sess1"):
    return ToolResultInput(
        session_id=session_id,
        call_tool_id=call_id,
        tool_result=ToolResult(success=1, result="ok"),
    )


def _task_with_channel(channel):
    task = MagicMock()
    task.node.tool_channel = channel
    task.node.scope = "owner"
    return task


class TestSubmitToolResult:
    @pytest.mark.asyncio
    async def test_matched_publishes_and_returns_received(self):
        channel = ToolResultChannel()
        svc = _mock_svc(task=_task_with_channel(channel))

        result = await submit_tool_result(_tool_result_input(), svc, MagicMock(user_id="owner"))

        assert result.success is True
        assert result.data.status == "received"
        # The published result is observable by a waiter.
        assert await channel.wait_for("call_1") == {"success": 1, "error": None, "result": "ok"}

    @pytest.mark.asyncio
    async def test_late_report_returns_ignored(self):
        channel = ToolResultChannel()
        # Future already settled — simulates a report arriving after the waiter
        # timed out / a duplicate.
        await channel.publish("call_1", {"success": 1})
        svc = _mock_svc(task=_task_with_channel(channel))

        result = await submit_tool_result(_tool_result_input(), svc, MagicMock(user_id="owner"))

        assert result.success is True
        assert result.data.status == "ignored"

    @pytest.mark.asyncio
    async def test_unknown_task_returns_not_found(self):
        svc = _mock_svc(task=None)

        result = await submit_tool_result(_tool_result_input(), svc, MagicMock(user_id="owner"))

        assert result.success is False
        assert result.errorCode == "TASK_NOT_FOUND"


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", [0, 1])
async def test_http_tool_result_requires_the_session_owner(tmp_path, decision):
    """An authenticated project peer cannot accept or cancel another user's review."""
    import asyncio
    from types import SimpleNamespace

    from fastapi import FastAPI, Request
    from httpx import ASGITransport, AsyncClient

    from datus.api.deps import get_app_context, get_datus_service
    from datus.api.routes.chat_routes import router
    from datus.tools.proxy.semantic_plan_review import apply_semantic_plan_review
    from tests.unit_tests.semantic_plan_support import plan_writer

    writer = plan_writer(tmp_path)
    node = SimpleNamespace(
        action_bus=MagicMock(),
        semantic_plan_file_tool=writer,
        tools=writer.available_tools(),
        tool_channel=ToolResultChannel(),
        proxied_tool_names=set(),
        scope="owner",
    )
    apply_semantic_plan_review(node)
    svc = _mock_svc(SimpleNamespace(node=node, status="running"))
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_datus_service] = lambda: svc

    def context(request: Request):
        return SimpleNamespace(user_id=request.headers["x-user"])

    app.dependency_overrides[get_app_context] = context
    pending = asyncio.create_task(
        node.tools[0].on_invoke_tool(
            SimpleNamespace(tool_call_id="plan-call"), json.dumps({"model_name": "sales", "plan_json": {}})
        )
    )
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            query = {"session_id": "s1", "call_tool_id": "plan-call"}
            for _ in range(100):
                if "plan-call" in node.tool_review_previews:
                    break
                await asyncio.sleep(0.01)
            preview = node.tool_review_previews["plan-call"]
            payload = {**query, "tool_result": {"success": decision}}
            for _ in range(2):
                rejected = await client.post("/api/v1/chat/tool_result", json=payload, headers={"x-user": "peer"})
                assert rejected.status_code == 404
                assert not pending.done()
                assert not list(tmp_path.rglob("semantic-model-plan.json"))
            accepted = await client.post(
                "/api/v1/chat/tool_result", json={**query, "tool_result": {"success": 1}}, headers={"x-user": "owner"}
            )
            assert accepted.status_code == 200
            result = await pending
            assert result["result"]["review_status"] == "accepted"
            assert (tmp_path / preview["filePath"]).read_text() == preview["newText"]
    finally:
        node.tool_channel.cancel_all()
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("user,status", [("owner", 200), ("peer", 404)])
async def test_resume_stream_is_scoped_to_the_task_owner(user, status):
    from types import SimpleNamespace

    from fastapi import FastAPI, Request
    from httpx import ASGITransport, AsyncClient

    from datus.api.deps import get_app_context, get_datus_service
    from datus.api.routes.chat_routes import router
    from datus.api.services.chat_task_manager import ChatTask, ChatTaskManager

    task = ChatTask("review-session", None, user_id="owner")
    task.status = "completed"
    manager = ChatTaskManager()
    manager._completed_tasks[task.session_id] = task
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_datus_service] = lambda: SimpleNamespace(
        task_manager=manager, acquire_request=lambda **kwargs: True, release_request=lambda: None
    )

    def context(request: Request):
        return SimpleNamespace(user_id=request.headers["x-user"])

    app.dependency_overrides[get_app_context] = context
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chat/resume", json={"session_id": task.session_id}, headers={"x-user": user}
        )
    assert response.status_code == status


class TestSemanticPlanReviewDecisions:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", ["accepted", "changes_requested", "cancelled"])
    async def test_review_delivery_is_idempotent_and_leaves_the_task_running(self, status):
        from types import SimpleNamespace

        from datus.tools.proxy.semantic_plan_review import SemanticPlanReviewContext

        channel = ToolResultChannel()
        context = SemanticPlanReviewContext(channel, set(), previews={"review": {"newText": "frozen"}})
        task = SimpleNamespace(
            node=SimpleNamespace(scope="owner", tool_channel=channel, semantic_plan_review_context=context)
        )
        svc = _mock_svc(task)
        svc.task_manager.stop_task = AsyncMock(return_value=True)
        svc.task_manager._push_event = AsyncMock()

        decision = {"review_status": status}
        if status == "changes_requested":
            decision["feedback"] = "Remove refund_amount"
        request = ToolResultInput(
            session_id="session",
            call_tool_id="review",
            tool_result=ToolResult(success=int(status == "accepted"), result=decision),
        )
        auth = SimpleNamespace(user_id="owner")
        first = await submit_tool_result(request, svc, auth)
        second = await submit_tool_result(request, svc, auth)
        assert first.success and second.success
        assert first.data.status == second.data.status == "received"
        svc.task_manager.stop_task.assert_not_awaited()
        svc.task_manager._push_event.assert_not_awaited()
        assert await channel.wait_for("review", timeout=1) == request.tool_result.model_dump()
        conflicting = ToolResultInput(
            session_id="session",
            call_tool_id="review",
            tool_result=ToolResult(
                success=int(status == "cancelled"),
                result={"review_status": "cancelled" if status != "cancelled" else "accepted"},
            ),
        )
        assert (await submit_tool_result(conflicting, svc, auth)).errorCode == "REVIEW_ALREADY_RESOLVED"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("feedback", ["", "  ", ["metric"], "x" * 4001])
    async def test_invalid_feedback_leaves_the_review_waiting(self, feedback):
        from types import SimpleNamespace

        from datus.tools.proxy.semantic_plan_review import SemanticPlanReviewContext

        channel = ToolResultChannel()
        context = SemanticPlanReviewContext(channel, set(), previews={"review": {}})
        task = SimpleNamespace(
            node=SimpleNamespace(scope="owner", tool_channel=channel, semantic_plan_review_context=context)
        )
        request = ToolResultInput(
            session_id="session",
            call_tool_id="review",
            tool_result=ToolResult(success=0, result={"review_status": "changes_requested", "feedback": feedback}),
        )
        response = await submit_tool_result(request, _mock_svc(task), SimpleNamespace(user_id="owner"))
        assert response.errorCode == "INVALID_REVIEW"
        assert not context.decisions


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "owner,run_id,status,code",
    [
        ("other", "run-1", "running", "SESSION_NOT_FOUND"),
        ("u1", "previous-run", "running", "SESSION_NOT_RUNNING"),
        ("u1", "run-1", "completed", "SESSION_NOT_RUNNING"),
    ],
)
async def test_live_permission_rejects_wrong_owner_or_turn(owner, run_id, status, code):
    from types import SimpleNamespace

    from datus.api.models.chat_models import UpdatePermissionModeInput
    from datus.api.routes.chat_routes import update_permission_mode

    task = SimpleNamespace(user_id=owner, run_id="run-1", status=status)
    result = await update_permission_mode(
        UpdatePermissionModeInput(session_id="s1", run_id=run_id, permission_mode="dangerous"),
        _mock_svc(task),
        SimpleNamespace(user_id="u1"),
    )
    assert result.success is False
    assert result.errorCode == code


@pytest.mark.asyncio
async def test_live_permission_updates_only_requested_task():
    from types import SimpleNamespace

    from datus.api.models.chat_models import UpdatePermissionModeInput
    from datus.api.routes.chat_routes import update_permission_mode
    from datus.tools.permission.live_profile import LivePermissionProfile

    state = LivePermissionProfile(SimpleNamespace(_raw_permissions={}), "normal")
    task = SimpleNamespace(
        user_id="u1", session_id="s1", run_id="run-1", status="running", live_permission_profile=state
    )
    result = await update_permission_mode(
        UpdatePermissionModeInput(session_id="s1", run_id="run-1", permission_mode="dangerous"),
        _mock_svc(task),
        SimpleNamespace(user_id="u1"),
    )
    assert result.success is True
    assert result.data["permission_mode"] == state.profile == "dangerous"


@pytest.mark.asyncio
async def test_rename_preserves_history_and_pagination_in_the_callers_scope(tmp_path):
    from types import SimpleNamespace

    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from datus.api.deps import get_app_context, get_datus_service
    from datus.api.routes.chat_routes import router
    from datus.api.services.chat_service import ChatService
    from datus.models.session_manager import SessionManager

    sid = "sales_session_first"
    manager = SessionManager(session_dir=str(tmp_path), scope="alice")
    for session_id in (sid, "sales_session_next"):
        session = manager.get_session(session_id)
        await session.add_items([{"role": "user", "content": "Weekly figures"}])
        session.close()

    service = ChatService(SimpleNamespace(session_dir=str(tmp_path)))
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_datus_service] = lambda: SimpleNamespace(chat=service)
    context = SimpleNamespace(user_id="alice")
    app.dependency_overrides[get_app_context] = lambda: context
    endpoint = f"/api/v1/chat/sessions/{sid}"
    name = "📊" * 64
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        before = service.list_sessions(user_id="alice").data
        first = service.list_sessions(user_id="alice", limit=1).data
        original = manager.get_session_messages(sid)
        for invalid in ["   ", name + "!", "line\nbreak", None]:
            response = await client.put(endpoint, json={"display_name": invalid})
            assert response.status_code == 422

        context.user_id = "bob"
        denied = await client.put(endpoint, json={"display_name": "Not mine"})
        assert denied.json()["errorCode"] == "SESSION_NOT_FOUND"
        assert service.list_sessions(user_id="bob").data.total_count == 0
        assert service.list_sessions(user_id="alice").data == before

        context.user_id = "alice"
        saved = await client.put(endpoint, json={"display_name": f"  {name}  "})
        assert saved.json()["data"] == {"display_name": name}
        page = await client.get("/api/v1/chat/history/page", params={"session_id": sid})
        assert page.json()["data"]["display_name"] == name
        assert manager.get_session_messages(sid) == original
        after = service.list_sessions(user_id="alice").data
        assert next(row for row in after.sessions if row.session_id == sid).display_name == name
        assert next(row for row in after.sessions if row.session_id == sid).user_query == "Weekly figures"
        assert [row.session_id for row in service.list_sessions(user_id="alice", limit=1).data.sessions] == [
            row.session_id for row in first.sessions
        ]
        for row in after.sessions:
            row.display_name = None
        assert before == after

        with patch.object(SessionManager, "rename_session", side_effect=OSError("unavailable")):
            failed = await client.put(endpoint, json={"display_name": "Retry"})
            assert failed.json()["errorCode"] == "SESSION_RENAME_ERROR"
        with patch("datus.api.routes.chat_routes._FUSE_IO_TIMEOUT", 0):
            timeout = await client.put(endpoint, json={"display_name": "Timeout"})
            assert timeout.json()["errorCode"] == "REQUEST_TIMEOUT"
        assert service.get_history(sid, user_id="alice").data.display_name == name
