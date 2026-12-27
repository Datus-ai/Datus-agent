# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Unit tests for ``datus.models.base.LLMBaseModel.test_connection``."""

from __future__ import annotations

import asyncio
import json
from typing import Any, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from datus.configuration.agent_config import ModelConfig
from datus.models.base import LLMBaseModel

pytestmark = pytest.mark.ci


class _StubModel(LLMBaseModel):
    """Minimal concrete subclass exposing a controllable ``generate``.

    Inheriting from :class:`LLMBaseModel` without implementing every
    abstract method would trigger TypeError on instantiation, so the
    stub satisfies the full interface with no-op coroutines for the
    unused branches.
    """

    def __init__(self, responder):
        self.model_config = ModelConfig(type="stub", api_key="", model="stub", base_url=None)
        self._responder = responder

    def generate(self, prompt: Any, enable_thinking: bool = False, **kwargs):  # type: ignore[override]
        return self._responder(prompt, **kwargs)

    def generate_with_json_output(self, prompt: Any, **kwargs):  # type: ignore[override]
        raise NotImplementedError

    async def generate_with_tools(self, *args, **kwargs):  # type: ignore[override]
        raise NotImplementedError

    async def generate_with_tools_stream(self, *args, **kwargs):  # type: ignore[override]
        raise NotImplementedError

    def token_count(self, prompt: str) -> int:  # type: ignore[override]
        return 0

    def context_length(self):  # type: ignore[override]
        return None


def test_summary_capacity_supports_models_without_output_spec_lookup():
    model = _StubModel(lambda *_args, **_kwargs: "ok")
    model.model_config.context_length = 128000
    # Some model implementations only expose config + context_length. An
    # explicit summary output limit must work without a vendor max_tokens API.
    capacity = model.request_capacity()
    assert capacity.check({"messages": [{"role": "user", "content": "Summarize the saved facts"}]}, output=4000) > 0


def test_model_without_spec_lookup_or_capacity_settings_uses_default_budget():
    model = _StubModel(lambda *_args, **_kwargs: "ok")
    capacity = model.request_capacity()
    assert capacity.context_length == 1048576
    assert capacity.default_output == 384000
    assert model.check_request({"messages": [{"role": "user", "content": "hello"}]})["max_tokens"] == 384000


@pytest.mark.parametrize("getter_fails", [False, True])
def test_catalog_output_is_used_when_model_has_no_output_default(monkeypatch, getter_fails):
    import litellm

    monkeypatch.setattr(
        litellm, "model_cost", {"catalog-only": {"max_input_tokens": 128000, "max_output_tokens": 16384}}
    )
    model = _StubModel(lambda *_args, **_kwargs: "ok")
    model.model_config.model = "catalog-only"
    if getter_fails:
        monkeypatch.setattr(model, "max_tokens", MagicMock(side_effect=OSError("unavailable")))
    capacity = model.request_capacity()
    assert capacity.default_output == capacity.output_ceiling
    assert model.check_request({"input": "hello"})["max_tokens"] == capacity.output_ceiling


class TestTestConnection:
    def test_returns_ok_on_successful_generate(self):
        model = _StubModel(lambda _p, **_k: "pong")
        ok, err = asyncio.run(model.test_connection(timeout=1.0))
        assert ok is True
        assert err == ""

    def test_returns_false_on_empty_response(self):
        model = _StubModel(lambda _p, **_k: "   ")
        ok, err = asyncio.run(model.test_connection(timeout=1.0))
        assert ok is False
        assert "empty" in err.lower()

    def test_returns_false_on_exception(self):
        def _fail(_p, **_k):
            raise RuntimeError("down")

        model = _StubModel(_fail)
        ok, err = asyncio.run(model.test_connection(timeout=1.0))
        assert ok is False
        assert "down" in err

    def test_returns_false_on_timeout(self):
        model = _StubModel(MagicMock(return_value="ignored"))
        with patch("datus.models.base.asyncio.wait_for", side_effect=asyncio.TimeoutError):
            ok, err = asyncio.run(model.test_connection(timeout=0.05))
        assert ok is False
        assert "timed out" in err.lower()


class TestCreateModelCache:
    """``create_model`` keeps an LRU cache so ``/model`` switches stay cheap."""

    def _agent_config(self, model_config: ModelConfig):
        cfg = MagicMock()
        cfg.active_model.return_value = model_config
        cfg.model_config.return_value = model_config
        cfg.resolve_model_ref.return_value = model_config
        cfg.models = {"custom": model_config}
        cfg.session_dir = None
        return cfg

    def _patch_constructor(self):
        sentinel = object()
        module = MagicMock()
        instance = MagicMock(name="LLMInstance")
        module.OpenAIModel = MagicMock(return_value=instance)
        return sentinel, module, instance

    def _fresh_cache(self):
        """Reset the process-wide model cache between tests."""
        LLMBaseModel._MODEL_CACHE.clear()

    def test_same_config_returns_cached_instance(self):
        self._fresh_cache()
        cfg_a = ModelConfig(type="openai", api_key="k", model="gpt-4.1", base_url="https://a")
        agent_cfg = self._agent_config(cfg_a)
        _, module, instance = self._patch_constructor()
        with patch.dict("sys.modules", {"datus.models.openai_model": module}):
            first = LLMBaseModel.create_model(agent_cfg)
            second = LLMBaseModel.create_model(agent_cfg)
        assert first is second
        module.OpenAIModel.assert_called_once()

    def test_different_model_yields_new_instance(self):
        self._fresh_cache()
        cfg_a = ModelConfig(type="openai", api_key="k", model="gpt-4.1", base_url="https://a")
        cfg_b = ModelConfig(type="openai", api_key="k", model="gpt-4o", base_url="https://a")
        module = MagicMock()
        module.OpenAIModel = MagicMock(side_effect=lambda **kw: MagicMock(name="Instance"))
        with patch.dict("sys.modules", {"datus.models.openai_model": module}):
            a1 = LLMBaseModel.create_model(self._agent_config(cfg_a))
            b1 = LLMBaseModel.create_model(self._agent_config(cfg_b))
            a2 = LLMBaseModel.create_model(self._agent_config(cfg_a))
        assert a1 is not b1
        assert a1 is a2, "switching back to the original model should hit the cache"
        assert module.OpenAIModel.call_count == 2

    def test_cache_eviction_respects_maxsize(self):
        self._fresh_cache()
        module = MagicMock()
        module.OpenAIModel = MagicMock(side_effect=lambda **kw: MagicMock(name="Instance"))
        with patch.dict("sys.modules", {"datus.models.openai_model": module}):
            for i in range(LLMBaseModel._MODEL_CACHE_MAXSIZE + 2):
                cfg = ModelConfig(type="openai", api_key="k", model=f"m{i}", base_url="https://a")
                LLMBaseModel.create_model(self._agent_config(cfg))
        assert len(LLMBaseModel._MODEL_CACHE) == LLMBaseModel._MODEL_CACHE_MAXSIZE

    def test_different_reasoning_effort_yields_new_instance(self):
        """Changing ``reasoning_effort`` must bust the cache so the new adapter
        picks up the fresh effort level instead of reusing a stale binding."""
        self._fresh_cache()
        cfg_low = ModelConfig(type="openai", api_key="k", model="gpt-4.1", reasoning_effort="low")
        cfg_high = ModelConfig(type="openai", api_key="k", model="gpt-4.1", reasoning_effort="high")
        module = MagicMock()
        module.OpenAIModel = MagicMock(side_effect=lambda **kw: MagicMock(name="Instance"))
        with patch.dict("sys.modules", {"datus.models.openai_model": module}):
            low = LLMBaseModel.create_model(self._agent_config(cfg_low))
            high = LLMBaseModel.create_model(self._agent_config(cfg_high))
        assert low is not high
        assert module.OpenAIModel.call_count == 2

    def test_different_enable_thinking_yields_new_instance(self):
        """Toggling ``enable_thinking`` must bust the cache (previously a bug)."""
        self._fresh_cache()
        cfg_off = ModelConfig(type="openai", api_key="k", model="gpt-4.1", enable_thinking=False)
        cfg_on = ModelConfig(type="openai", api_key="k", model="gpt-4.1", enable_thinking=True)
        module = MagicMock()
        module.OpenAIModel = MagicMock(side_effect=lambda **kw: MagicMock(name="Instance"))
        with patch.dict("sys.modules", {"datus.models.openai_model": module}):
            off = LLMBaseModel.create_model(self._agent_config(cfg_off))
            on = LLMBaseModel.create_model(self._agent_config(cfg_on))
        assert off is not on
        assert module.OpenAIModel.call_count == 2


# ---------------------------------------------------------------------------
# Mid-run message insertion — shared drain contract + SDK input filter
# ---------------------------------------------------------------------------


class _RecordingBroker:
    def __init__(self, explode: bool = False):
        self.emitted: list[str] = []
        self._explode = explode

    def emit_user_insert(self, text: str) -> None:
        if self._explode:
            raise RuntimeError("broker down")
        self.emitted.append(text)


class TestDrainPendingUserInserts:
    """Contract for the single definition of "flush staged user messages".

    Every provider path (agents-SDK filter, Claude's native Anthropic loop)
    routes through this helper, so the invariants below are what keep the
    three paths behaving identically.
    """

    def test_no_queue_returns_empty(self):
        assert LLMBaseModel.drain_pending_user_inserts(None) == []

    def test_drains_fifo_and_empties_queue(self):
        from datus.cli.execution_state import PendingInputQueue

        queue = PendingInputQueue()
        queue.push("first")
        queue.push("second")

        assert LLMBaseModel.drain_pending_user_inserts(queue) == ["first", "second"]
        assert len(queue) == 0

    def test_interrupted_run_leaves_queue_intact(self):
        """An aborting run must not consume text the user will re-send.

        Draining here would delete the message from the queue *and* never
        deliver it: the interrupted run makes no further LLM call, so the
        text would vanish silently.
        """
        from datus.cli.execution_state import InterruptController, PendingInputQueue

        queue = PendingInputQueue()
        queue.push("steer me")
        controller = InterruptController()
        controller.interrupt()

        assert LLMBaseModel.drain_pending_user_inserts(queue, interrupt_controller=controller) == []
        assert queue.snapshot() == ["steer me"]

    def test_emits_each_message_to_the_broker(self):
        from datus.cli.execution_state import PendingInputQueue

        queue = PendingInputQueue()
        queue.push("a")
        queue.push("b")
        broker = _RecordingBroker()

        drained = LLMBaseModel.drain_pending_user_inserts(queue, interaction_broker=broker)

        assert drained == ["a", "b"]
        assert broker.emitted == ["a", "b"]

    def test_broker_failure_still_delivers_text_to_the_model(self):
        """Transcript rendering is best-effort; the model input is not."""
        from datus.cli.execution_state import PendingInputQueue

        queue = PendingInputQueue()
        queue.push("a")

        assert LLMBaseModel.drain_pending_user_inserts(queue, interaction_broker=_RecordingBroker(explode=True)) == [
            "a"
        ]

    def test_broken_queue_does_not_propagate(self):
        """A queue hiccup must never abort the agent run."""
        broken = MagicMock()
        broken.drain.side_effect = RuntimeError("queue exploded")

        assert LLMBaseModel.drain_pending_user_inserts(broken) == []


class TestMissingToolFeedback:
    """Unknown tools must reach the model as results within the same run."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_queue", [False, True])
    @pytest.mark.parametrize("tool_name", ["task", "removed_tool"])
    async def test_missing_tool_can_be_corrected_without_replaying_user_input(
        self, tmp_path, two_turn_agents_model, with_queue, tool_name
    ):
        from agents import Agent, Runner

        from datus.cli.execution_state import PendingInputQueue
        from datus.models.sqlite_session import DatusSQLiteSession

        model = two_turn_agents_model(tool_name=tool_name, final_text="Recovered")
        session = DatusSQLiteSession(
            session_id="missing_tool", db_path=str(tmp_path / "session.db"), create_tables=True
        )
        config = LLMBaseModel._build_run_config(
            MagicMock(),
            pending_input_queue=PendingInputQueue() if with_queue else None,
            session=session,
        )
        try:
            result = Runner.run_streamed(
                Agent(name="gen_visual_report", model=model),
                input="Edit the existing chart",
                session=session,
                max_turns=3,
                run_config=config,
            )
            async for _ in result.stream_events():
                pass

            assert result.final_output == "Recovered"
            feedback = [item for item in model.inputs[1] if item.get("type") == "function_call_output"]
            assert len(feedback) == 1
            assert feedback[0]["call_id"] == "call_1"
            assert tool_name in feedback[0]["output"]
            assert "not found" in feedback[0]["output"].lower()
            from datus.schemas.tool_summary import detect_tool_failure

            assert detect_tool_failure(feedback[0]["output"]) is True
            items = await session.get_items()
            assert sum(item.get("role") == "user" for item in items) == 1
            assert sum(item.get("type") == "function_call_output" for item in items) == 1
        finally:
            session.close()

    @pytest.mark.asyncio
    async def test_repeated_missing_tool_calls_still_obey_max_turns(self, scripted_agents_model):
        from agents import Agent, Runner
        from agents.exceptions import MaxTurnsExceeded

        model = scripted_agents_model(script=("tool",) * 3, tool_name="task")
        result = Runner.run_streamed(
            Agent(name="gen_visual_report", model=model),
            input="Edit the existing chart",
            max_turns=2,
            run_config=LLMBaseModel._build_run_config(MagicMock()),
        )
        with pytest.raises(MaxTurnsExceeded):
            async for _ in result.stream_events():
                pass
        assert model.turn == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", ["openai", "codex"])
    @pytest.mark.parametrize(
        "tool_name, tool_result, failed",
        [
            ("task", None, True),
            ("probe_tool", "ok", False),
            ("probe_tool", "Tool task not found in archived notes", False),
            ("probe_tool", '{"success": 1, "result": "saved"}', False),
            ("probe_tool", '{"success": 0, "error": "rejected"}', True),
        ],
    )
    async def test_stream_consumers_preserve_tool_result_status(
        self, tmp_path, two_turn_agents_model, route, monkeypatch, tool_name, tool_result, failed
    ):
        from agents import function_tool

        from datus.models.sqlite_session import DatusSQLiteSession
        from datus.schemas.action_history import ActionHistoryManager, ActionRole, ActionStatus

        @function_tool
        def probe_tool() -> str:
            """Return an existing tool's unchanged payload."""
            return tool_result

        fake = two_turn_agents_model(tool_name=tool_name, final_text="Recovered")
        if route == "codex":
            from datus.models.codex_model import CodexModel

            with patch("datus.models.codex_model.OAuthManager"):
                model = CodexModel(ModelConfig(type="codex", model="gpt-test", api_key="", auth_type="oauth"))
            monkeypatch.setattr(model, "_refresh_client_token", lambda: None)
            monkeypatch.setattr(model, "_get_responses_model", lambda: fake)
        else:
            from datus.models.openai_model import OpenAIModel

            model = OpenAIModel(ModelConfig(type="openai", model="gpt-test", api_key="test", retry_interval=0))
            monkeypatch.setattr(model.litellm_adapter, "get_agents_sdk_model", lambda: fake)
        session = DatusSQLiteSession(
            session_id="tool_status", db_path=str(tmp_path / "tool_status.db"), create_tables=True
        )
        try:
            actions = [
                action
                async for action in model.generate_with_tools_stream(
                    "Edit the existing chart",
                    tools=[probe_tool],
                    session=session,
                    max_turns=3,
                    action_history_manager=ActionHistoryManager(),
                    agent_name="gen_visual_report",
                )
            ]
            completed = [action for action in actions if action.role == ActionRole.TOOL and action.output]
            assert len(completed) == 1
            assert completed[0].action_type == tool_name
            assert completed[0].status == (ActionStatus.FAILED if failed else ActionStatus.SUCCESS)
            assert completed[0].output["success"] is (not failed)
            assert fake.turn == 2
            assert sum(item.get("role") == "user" for item in await session.get_items()) == 1
        finally:
            session.close()

    def test_other_sdk_tool_errors_keep_the_default_format(self):
        from agents import RunContextWrapper
        from agents.run_config import ToolErrorFormatterArgs

        config = LLMBaseModel._build_run_config(MagicMock())
        assert (
            config.tool_error_formatter(
                ToolErrorFormatterArgs(
                    kind="approval_rejected",
                    tool_type="function",
                    tool_name="write_file",
                    call_id="denied_write",
                    default_message="User denied this call",
                    run_context=RunContextWrapper(context=None),
                )
            )
            is None
        )


class TestBuildRunConfigDeliversInsertAtTurnBoundary:
    """End-to-end through the real SDK turn loop.

    ``_build_run_config`` lives on the base class precisely so every
    agents-SDK-driven provider gets the filter. These tests drive
    ``Runner.run_streamed`` for real (stub model, no network) and assert the
    turn on which the model first sees an inserted message — the thing a
    mocked Runner cannot check.
    """

    @staticmethod
    async def _run(model, queue, tool_pushes: str | None):
        from agents import Agent, Runner, function_tool

        @function_tool
        def probe_tool() -> str:
            """Probe tool; the user types while it runs."""
            if tool_pushes is not None:
                queue.push(tool_pushes)
            return "tool finished"

        agent = Agent(name="probe_agent", instructions="", model=model, tools=[probe_tool])
        run_config = LLMBaseModel._build_run_config(
            MagicMock(),
            pending_input_queue=queue,
            session=None,
            agent_name="probe_agent",
        )
        result = Runner.run_streamed(agent, input="start", max_turns=5, run_config=run_config)
        async for _ in result.stream_events():
            pass

    def test_message_typed_during_tool_call_reaches_the_next_turn(self, two_turn_agents_model):
        """The whole point of insertion: steer the run already in progress.

        Before the fix on the codex/native paths this text only arrived after
        the run had finished, via the chat layer's auto-continuation.
        """
        from datus.cli.execution_state import PendingInputQueue

        model = two_turn_agents_model()
        queue = PendingInputQueue()

        asyncio.run(self._run(model, queue, tool_pushes="STOP_AND_CHECK"))

        assert model.turn == 2
        assert not model.saw_on_turn(0, "STOP_AND_CHECK")
        assert model.saw_on_turn(1, "STOP_AND_CHECK")
        assert len(queue) == 0

    def test_inserted_text_arrives_as_a_user_role_item(self, two_turn_agents_model):
        """Injection must be a user message, not an edit of the tool result."""
        from datus.cli.execution_state import PendingInputQueue

        model = two_turn_agents_model()
        queue = PendingInputQueue()

        asyncio.run(self._run(model, queue, tool_pushes="STOP_AND_CHECK"))

        injected = [
            item
            for item in model.inputs[1]
            if isinstance(item, dict) and item.get("role") == "user" and "STOP_AND_CHECK" in json.dumps(item)
        ]
        assert len(injected) == 1
        assert injected[0]["content"] == [{"type": "input_text", "text": "STOP_AND_CHECK"}]

    def test_idle_queue_leaves_turn_input_untouched(self, two_turn_agents_model):
        """No staged text → the filter is a no-op, not an empty user message."""
        from datus.cli.execution_state import PendingInputQueue

        model = two_turn_agents_model()
        queue = PendingInputQueue()

        asyncio.run(self._run(model, queue, tool_pushes=None))

        assert model.turn == 2
        for turn_input in model.inputs:
            assert all(
                not (isinstance(item, dict) and item.get("role") == "user" and item.get("content") == [])
                for item in turn_input
            )


class TestSummarizeItemsDefault:
    """``LLMBaseModel.summarize_items``: a session-less, tool-less single call
    over an explicit transcript. This is what keeps the compaction summary from
    writing into (or reading from) the live session mid-run."""

    @pytest.mark.asyncio
    async def test_appends_prompt_as_user_item_and_runs_without_session_or_tools(self):
        model = MagicMock()
        model.generate_with_tools = AsyncMock(return_value={"content": "S", "usage": {"output_tokens": 3}})
        items = [
            {"role": "user", "content": "start"},
            {"type": "function_call", "call_id": "c1", "name": "t", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "big"},
        ]

        result = await LLMBaseModel.summarize_items(
            model, items, instruction="sys", prompt="SUMMARIZE", agent_name="chat"
        )

        assert result == {"content": "S", "usage": {"output_tokens": 3}}
        kwargs = model.generate_with_tools.await_args.kwargs
        assert kwargs["prompt"] == items + [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "SUMMARIZE"}]}
        ]
        assert kwargs["session"] is None
        assert kwargs["tools"] is None
        assert kwargs["mcp_servers"] is None
        assert kwargs["max_turns"] == 1
        assert kwargs["instruction"] == "sys"
        assert kwargs["agent_name"] == "chat"
        # The transcript passed in is not mutated.
        assert len(items) == 3

    @pytest.mark.asyncio
    async def test_rejects_non_responses_transcripts(self):
        from datus.utils.exceptions import DatusException

        model = MagicMock()
        model.generate_with_tools = AsyncMock()
        with pytest.raises(DatusException):
            await LLMBaseModel.summarize_items(model, [], instruction="", prompt="P", item_format="anthropic")
        model.generate_with_tools.assert_not_awaited()


class _CompactingFakeNode:
    """Node double for the SDK-loop tests below.

    Mirrors the real ``AgenticNode.compact_mid_turn`` contract: decide from
    ``base_tokens + estimate(tail)`` against a token budget, rebuild the view
    with ``build_mid_turn_view`` and persist it to the session when one is
    wired. ``results`` can override the dict returned on each call.
    """

    def __init__(self, *, budget_tokens: int, session=None, results=None, summary: str = "SUMMARY", once: bool = False):
        from datus.configuration.agent_config import CompactConfig

        self.context_length = 1000
        self.running_turn_usage = None
        self._compact_cfg = CompactConfig()
        self._budget = budget_tokens
        self._session = session
        self._results = list(results or [])
        self._summary = summary
        # ``once``: after one major rewrite report noop forever, standing in for
        # the real node's ratio dropping once the context has been compacted.
        self._once = once
        self._done = False
        self.calls: List[dict] = []

    def _mid_turn_output_reserve(self) -> int:
        return 0

    async def compact_mid_turn(
        self,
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
        from datus.agent.node.context_rewriter import build_mid_turn_view
        from datus.utils.token_estimate import estimate_tokens

        self.calls.append({"items": list(items), "base_tokens": base_tokens, "tail_start": tail_start})
        if self._results:
            return self._results.pop(0)
        if self._done or base_tokens + estimate_tokens(items[tail_start:]) < self._budget:
            return {"mode": "noop", "success": True, "items": items}
        view = build_mid_turn_view(items, self._summary, item_format=item_format, turn_request=turn_request)
        if self._session is not None:
            await self._session.clear_session()
            await self._session.add_items(view)
        if self._once:
            self._done = True
        return {"mode": "major", "success": True, "items": view, "summary": self._summary}


class TestBuildRunConfigCompactsMidRun:
    """End-to-end through the real SDK turn loop.

    A mid-turn compaction that only rewrote SQLite never changed what the
    in-flight run sent to the model (the SDK rebuilds each call's input from
    memory). These tests drive ``Runner.run_streamed`` for real (stub model,
    no network) and assert what each LLM call actually receives.
    """

    @staticmethod
    async def _run(model, rewriter, *, queue=None, session=None, tool_pushes=None, hooks=True, max_turns=8):
        from agents import Agent, Runner, function_tool

        @function_tool
        def probe_tool() -> str:
            """Probe tool returning a bulky result."""
            if tool_pushes is not None and queue is not None:
                queue.push(tool_pushes)
            return "result " + "x" * 400

        agent = Agent(
            name="probe_agent",
            instructions="",
            model=model,
            tools=[probe_tool],
            hooks=rewriter if hooks else None,
        )
        run_config = LLMBaseModel._build_run_config(
            MagicMock(),
            pending_input_queue=queue,
            session=session,
            agent_name="probe_agent",
            context_rewriter=rewriter,
        )
        result = Runner.run_streamed(agent, input="start", max_turns=max_turns, session=session, run_config=run_config)
        async for _ in result.stream_events():
            pass

    @staticmethod
    def _rewriter(node):
        from datus.agent.node.context_rewriter import MidTurnCompactor

        return MidTurnCompactor(node)

    @staticmethod
    def _call_ids(turn_input):
        return [item.get("call_id") for item in turn_input if isinstance(item, dict) and item.get("call_id")]

    @pytest.mark.asyncio
    async def test_turn_two_receives_the_compacted_view(self, scripted_agents_model):
        """The regression: a compaction decided before turn 2 must change what
        turn 2 is sent. On the pre-fix code turn 2 still carried ``call_1``."""
        from datus.agent.node.compact_prompts import MID_TURN_RESUME_PREFIX

        model = scripted_agents_model(["tool", "tool", "final"])
        node = _CompactingFakeNode(budget_tokens=150)  # a tool round crosses the line
        await self._run(model, self._rewriter(node))

        assert model.turn == 3
        turn2 = model.inputs[1]
        assert "call_1" not in self._call_ids(turn2)
        assert turn2[0]["role"] == "user" and "start" in json.dumps(turn2[0])
        assert any(item.get("role") == "assistant" and "SUMMARY" in json.dumps(item) for item in turn2)
        assert turn2[-1]["role"] == "user"
        assert turn2[-1]["content"][0]["text"].startswith(MID_TURN_RESUME_PREFIX)
        # The first input is checked but remains below this test's budget.
        assert model.inputs[0] == [{"role": "user", "content": "start"}]

    @pytest.mark.asyncio
    async def test_the_view_is_replayed_on_every_later_call(self, scripted_agents_model):
        """The SDK does not write the filter's output back, so turn 3 must be
        the same view plus turn 2's tool round — never the raw history."""
        model = scripted_agents_model(["tool", "tool", "final"])
        node = _CompactingFakeNode(budget_tokens=150, once=True)
        rewriter = self._rewriter(node)
        await self._run(model, rewriter)

        turn2, turn3 = model.inputs[1], model.inputs[2]
        assert turn3[: len(turn2)] == turn2
        tail_ids = self._call_ids(turn3[len(turn2) :])
        assert tail_ids == ["call_2", "call_2"]
        assert "call_1" not in self._call_ids(turn3)
        assert rewriter.compactions == 1  # compacted once, replayed after

    @pytest.mark.asyncio
    async def test_tail_estimate_pushes_the_decision_over_the_line(self, scripted_agents_model):
        """Usage reported by the last call is stale by the time the tool output
        lands; the estimate of the new items must count."""
        from datus.storage.session_state import ContextState

        model = scripted_agents_model(["tool", "tool", "final"])
        node = _CompactingFakeNode(budget_tokens=150)
        # Last call's input and output are under budget; with the ~160-token
        # tool output appended it is over.
        node._context_state = ContextState(90, 30)
        await self._run(model, self._rewriter(node))

        assert node.calls[1]["base_tokens"] == 120
        # The reported usage covers the prompt and the tool call the model made,
        # so only the tool output after them is estimated.
        assert node.calls[1]["tail_start"] == 2
        assert "call_1" not in self._call_ids(model.inputs[1])

    @pytest.mark.asyncio
    async def test_below_budget_leaves_the_run_untouched(self, scripted_agents_model):
        model = scripted_agents_model(["tool", "tool", "final"])
        node = _CompactingFakeNode(budget_tokens=10_000)
        rewriter = self._rewriter(node)
        await self._run(model, rewriter)

        assert rewriter.compactions == 0
        assert self._call_ids(model.inputs[2]) == ["call_1", "call_1", "call_2", "call_2"]

    @pytest.mark.asyncio
    async def test_session_mirrors_the_view_after_the_run(self, scripted_agents_model, tmp_path):
        """SQLite must equal the view plus everything appended afterwards — no
        pre-compaction tool rounds, no duplicated prompt."""
        from agents.extensions.memory import AdvancedSQLiteSession

        session = AdvancedSQLiteSession(session_id="sid_compact", db_path=str(tmp_path / "s.db"), create_tables=True)
        model = scripted_agents_model(["tool", "tool", "final"])
        node = _CompactingFakeNode(budget_tokens=150, session=session, once=True)
        await self._run(model, self._rewriter(node), session=session)

        stored = await session.get_items()
        turn3 = model.inputs[2]
        # The persisted history is exactly what the last call saw, plus the
        # final assistant message the model produced on that call.
        assert stored[: len(turn3)] == turn3
        assert len(stored) == len(turn3) + 1
        assert stored[-1]["role"] == "assistant" and "done" in json.dumps(stored[-1])
        assert "call_1" not in self._call_ids(stored)
        assert sum(1 for it in stored if it.get("role") == "user" and "start" in json.dumps(it)) == 1

    @pytest.mark.asyncio
    async def test_insert_in_the_same_call_lands_after_the_resume_and_stays_visible(self, scripted_agents_model):
        """A message typed while tool 1 runs is drained in the same filter call
        that compacts. It must trail the resume instruction (compaction first,
        then inserts) and still be present on turn 3 — on the pre-fix code an
        insert was visible for exactly one call and then vanished."""
        from datus.cli.execution_state import PendingInputQueue

        model = scripted_agents_model(["tool", "tool", "final"])
        node = _CompactingFakeNode(budget_tokens=150, once=True)
        queue = PendingInputQueue()
        await self._run(model, self._rewriter(node), queue=queue, tool_pushes="STOP_AND_CHECK")

        turn2, turn3 = model.inputs[1], model.inputs[2]
        assert "STOP_AND_CHECK" in json.dumps(turn2[1])
        assert turn2[-1]["content"][0]["text"].startswith("[DATUS_COMPACT_RESUME]")
        assert model.saw_on_turn(2, "STOP_AND_CHECK")
        assert turn3[: len(turn2)] == turn2
        assert len(queue) == 0

    @pytest.mark.asyncio
    async def test_insert_without_compaction_stays_visible_on_later_calls(self, scripted_agents_model):
        """Pinning fixes the pre-existing one-call visibility of inserts."""
        from datus.cli.execution_state import PendingInputQueue

        model = scripted_agents_model(["tool", "tool", "final"])
        node = _CompactingFakeNode(budget_tokens=10_000)
        queue = PendingInputQueue()
        await self._run(model, self._rewriter(node), queue=queue, tool_pushes="STOP_AND_CHECK")

        assert not model.saw_on_turn(0, "STOP_AND_CHECK")
        assert model.saw_on_turn(1, "STOP_AND_CHECK")
        assert model.saw_on_turn(2, "STOP_AND_CHECK")

    @pytest.mark.asyncio
    async def test_only_items_the_last_usage_missed_are_estimated_across_turns(self, scripted_agents_model, tmp_path):
        """Parallel tool results, a queued insert and the next turn's prompt are
        new; the model's own output is already in the reported usage."""
        from datus.cli.execution_state import PendingInputQueue
        from datus.models.sqlite_session import DatusSQLiteSession
        from datus.storage.session_state import ContextState

        node = _CompactingFakeNode(budget_tokens=1_000_000)

        async def run(script, queue=None, tool_pushes=None):
            model = scripted_agents_model(script, tool_calls=[("probe_tool", "{}")] * 2)
            rewriter = self._rewriter(node)

            async def report_usage(context, agent, response):
                node._context_state = ContextState(1000 * model.turn, 10, node._responses_in_request)

            rewriter.on_llm_end = report_usage
            session = DatusSQLiteSession(session_id="s", db_path=str(tmp_path / "s.db"), create_tables=True)
            first = len(node.calls)
            await self._run(model, rewriter, queue=queue, session=session, tool_pushes=tool_pushes)
            session.close()
            return [
                (c["base_tokens"], [i.get("type", i.get("role")) for i in c["items"][c["tail_start"] :]])
                for c in node.calls[first:]
            ]

        results = ["function_call_output"] * 2
        queue = PendingInputQueue()
        first_turn = await run(["tool", "tool", "final"], queue=queue, tool_pushes="STOP_AND_CHECK")
        # Each of the two parallel calls queues one insert.
        assert first_turn[1:] == [(1010, [*results, "message", "message"]), (2010, [*results, "message", "message"])]
        assert first_turn[0][1] == []  # a new session has no measurement: estimated whole
        assert await run(["tool", "final"]) == [(3010, ["user"]), (1010, results)]

    @pytest.mark.asyncio
    async def test_failures_trip_the_breaker_and_never_abort_the_run(self, scripted_agents_model):
        model = scripted_agents_model(["tool", "tool", "tool", "tool", "tool", "final"])
        failing = [{"mode": "major", "success": False}] * 10
        node = _CompactingFakeNode(budget_tokens=150, results=failing)
        await self._run(model, self._rewriter(node))

        assert model.turn == 6  # the run completed
        assert len(node.calls) == 3  # 3 strikes, then pass-through
        assert self._call_ids(model.inputs[-1])[:2] == ["call_1", "call_1"]

    @pytest.mark.asyncio
    async def test_a_new_run_starts_without_the_previous_overlay(self, scripted_agents_model):
        """``on_start`` resets the compactor, so a retried / follow-up run that
        re-reads the session is never spliced with a stale prefix."""
        model = scripted_agents_model(["tool", "final", "tool", "final"])
        node = _CompactingFakeNode(budget_tokens=150, once=True)
        rewriter = self._rewriter(node)
        await self._run(model, rewriter)
        assert rewriter.compactions == 1
        await self._run(model, rewriter)
        # Run 2 starts with a fresh overlay and checks the plain prompt again.
        # This once-only fake reports noop after its earlier compaction.
        assert model.inputs[2] == [{"role": "user", "content": "start"}]
        assert rewriter.compactions == 0
        assert "SUMMARY" not in json.dumps(model.inputs[3])

    def test_rewriter_alone_installs_the_filter(self):
        node = _CompactingFakeNode(budget_tokens=150)
        rc = LLMBaseModel._build_run_config(MagicMock(), context_rewriter=self._rewriter(node))
        assert rc is not None and rc.call_model_input_filter is not None


class TestUnifiedRequestCompaction:
    @pytest.mark.asyncio
    async def test_tool_discovery_failure_keeps_compacted_input_and_instructions(self, tmp_path):
        """An unavailable MCP tool list must not resurrect pre-compaction history."""
        from agents import Agent
        from agents.run import CallModelData, ModelInputData

        from datus.agent.node.context_rewriter import MidTurnCompactor
        from tests.unit_tests.agent.node.test_compact_helpers import TestMeasuredContextContracts

        node = TestMeasuredContextContracts._node(tmp_path)
        raw = [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "OLD_HISTORY " * 40000},
            {"role": "user", "content": "current request"},
        ]
        await node._session.add_items(raw)
        rewriter = MidTurnCompactor(node, refresh_instruction=lambda: "FRESH_SYSTEM")
        config = LLMBaseModel._build_run_config(MagicMock(), context_rewriter=rewriter, session=node._session)
        agent = Agent(name="test", instructions="OLD_SYSTEM")
        with patch.object(Agent, "get_all_tools", new=AsyncMock(return_value=[])) as discovery:
            first = await config.call_model_input_filter(
                CallModelData(ModelInputData(input=raw, instructions="OLD_SYSTEM"), agent, None)
            )
            assert first.instructions == "FRESH_SYSTEM"
            assert "OLD_HISTORY" not in json.dumps(first.input)
            tail = [{"role": "assistant", "content": "new response"}]
            discovery.side_effect = RuntimeError("MCP server unavailable")
            following = await config.call_model_input_filter(
                CallModelData(ModelInputData(input=raw + tail, instructions="OLD_SYSTEM"), agent, None)
            )
        assert following.input == first.input + tail
        assert following.instructions == "FRESH_SYSTEM"
        node._session.close()

    @pytest.mark.asyncio
    async def test_a_retried_run_keeps_the_refreshed_instruction(self, tmp_path):
        """A per-run reset must not restore the pre-compaction system prompt.

        ``generate_with_tools_stream`` rebuilds the SDK ``Agent`` from the
        instruction string captured when the stream call started, so every
        retry attempt re-supplies the prompt frozen before compaction — while
        the session already holds the compacted history and a major pass has
        dropped the prompt snapshot. The refresh therefore has to outlive the
        ``on_start`` reset that clears the per-run overlay.
        """
        from agents import Agent
        from agents.run import CallModelData, ModelInputData

        from datus.agent.node.context_rewriter import MidTurnCompactor
        from tests.unit_tests.agent.node.test_compact_helpers import TestMeasuredContextContracts

        node = TestMeasuredContextContracts._node(tmp_path)
        raw = [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "OLD_HISTORY " * 40000},
            {"role": "user", "content": "current request"},
        ]
        await node._session.add_items(raw)
        rewriter = MidTurnCompactor(node, refresh_instruction=lambda: "FRESH_SYSTEM")
        config = LLMBaseModel._build_run_config(MagicMock(), context_rewriter=rewriter, session=node._session)
        agent = Agent(name="test", instructions="OLD_SYSTEM")
        with patch.object(Agent, "get_all_tools", new=AsyncMock(return_value=[])):
            compacted = await config.call_model_input_filter(
                CallModelData(ModelInputData(input=raw, instructions="OLD_SYSTEM"), agent, None)
            )
            assert compacted.instructions == "FRESH_SYSTEM"

            # The transport error retry: the SDK starts a fresh run, so the
            # hook resets the overlay and the rebuilt agent hands the stale
            # instruction back to the filter.
            await rewriter.on_start(None, agent)
            retried = await config.call_model_input_filter(
                CallModelData(
                    ModelInputData(input=await node._session.get_items(), instructions="OLD_SYSTEM"), agent, None
                )
            )

        assert retried.instructions == "FRESH_SYSTEM"
        assert "OLD_HISTORY" not in json.dumps(retried.input)
        node._session.close()

    @pytest.mark.asyncio
    async def test_first_request_rewrites_history_and_refreshes_instructions(self, tmp_path, scripted_agents_model):
        """Both SDK requests use the rewritten history and refreshed system instruction."""
        from datus.agent.node.context_rewriter import MidTurnCompactor
        from tests.unit_tests.agent.node.test_compact_helpers import TestMeasuredContextContracts

        class RecordingModel(scripted_agents_model):
            async def stream_response(self, system_instructions, input, *args, **kwargs):
                self.instructions.append(system_instructions)
                async for event in super().stream_response(system_instructions, input, *args, **kwargs):
                    yield event

        node = TestMeasuredContextContracts._node(tmp_path)
        await node._session.add_items(
            [
                {"role": "user", "content": "old question"},
                {"role": "assistant", "content": "OLD_HISTORY " * 40000},
            ]
        )
        node._compact_cfg.major.mid_turn_enabled = False
        node._compact_cfg.minor.mid_turn_enabled = False
        model = RecordingModel(["tool", "final"])
        model.instructions = []
        rewriter = MidTurnCompactor(node, refresh_instruction=lambda: "FRESH_SYSTEM")
        await TestBuildRunConfigCompactsMidRun._run(model, rewriter, session=node._session)
        assert model.instructions == ["FRESH_SYSTEM", "FRESH_SYSTEM"]
        assert all("OLD_HISTORY" not in json.dumps(items) for items in model.inputs)
        assert all("start" in json.dumps(items) for items in model.inputs)
        stored = await node._session.get_items()
        assert stored[: len(model.inputs[-1])] == model.inputs[-1]
        assert len(stored) == len(model.inputs[-1]) + 1
        node._session.close()

    @pytest.mark.asyncio
    async def test_insert_is_included_in_first_request_capacity_check(self, scripted_agents_model):
        """Queued input is part of the checked view and preserves the original request."""
        from datus.cli.execution_state import PendingInputQueue

        model = scripted_agents_model(["final"])
        node = _CompactingFakeNode(budget_tokens=150, once=True)
        queue = PendingInputQueue()
        inserted = "USER_INSERT " * 100
        queue.push(inserted)
        await TestBuildRunConfigCompactsMidRun._run(
            model,
            TestBuildRunConfigCompactsMidRun._rewriter(node),
            queue=queue,
        )
        assert inserted in json.dumps(node.calls[0]["items"])
        sent = model.inputs[0]
        assert sent[0] == {"role": "user", "content": "start"}
        assert inserted in json.dumps(sent[1])
        assert "SUMMARY" in json.dumps(sent)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("compact", [False, True])
    async def test_first_request_keeps_the_question_before_queued_inserts(
        self, tmp_path, scripted_agents_model, compact
    ):
        from types import SimpleNamespace

        from datus.api.services.chat_service import ChatService
        from datus.api.services.history_pagination import get_history_page
        from datus.cli.execution_state import PendingInputQueue
        from tests.unit_tests.agent.node.test_compact_helpers import TestMeasuredContextContracts

        node = TestMeasuredContextContracts._node(tmp_path)
        await node._session.add_items(
            [
                {"role": "user", "content": "old question"},
                {"role": "assistant", "content": "OLD_HISTORY " * (40000 if compact else 1)},
            ]
        )
        queue = PendingInputQueue()
        queue.push("queued instruction")
        model = scripted_agents_model(["final"])
        rewriter = TestBuildRunConfigCompactsMidRun._rewriter(node)
        await TestBuildRunConfigCompactsMidRun._run(model, rewriter, queue=queue, session=node._session)
        assert rewriter.compactions == int(compact)
        service = ChatService(SimpleNamespace(session_dir=node.session_manager.session_dir))
        page = get_history_page(service, node.session_id, None, 10, None)
        assert [turn.text for turn in page.turns] == ["old question", "start", "queued instruction"]
        node._session.close()
