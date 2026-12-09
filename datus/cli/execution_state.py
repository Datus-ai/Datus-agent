# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

# -*- coding: utf-8 -*-
"""Interaction broker for async user interaction flow control."""

import asyncio
import threading
import uuid
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, AsyncGenerator, Callable, Dict, List, Optional

from datus.schemas.action_history import ActionHistory, ActionRole, ActionStatus
from datus.utils.loggings import get_logger

if TYPE_CHECKING:
    from datus.schemas.interaction_event import InteractionEvent

logger = get_logger(__name__)


class ExecutionInterrupted(Exception):
    """Raised when the user interrupts the current execution."""

    pass


class InterruptController:
    """Thread-safe interrupt controller for graceful execution cancellation."""

    def __init__(self):
        self._interrupted = threading.Event()
        self._callback_lock = threading.Lock()
        self._cancel_callbacks: Dict[str, Callable[[], None]] = {}

    def interrupt(self):
        """Signal interruption and wake any registered async operation.

        The event preserves the cooperative polling API used by tools and
        model adapters.  Cancellation callbacks provide the wake-up path for
        operations currently parked in an ``await`` (for example, waiting for
        the next LLM stream event), so interruption does not depend on the
        upstream API returning first.
        """
        with self._callback_lock:
            if self._interrupted.is_set():
                return
            self._interrupted.set()
            callbacks = tuple(self._cancel_callbacks.values())

        # Call outside the lock: callbacks may schedule work on another event
        # loop and must never block registration/unregistration.
        for callback in callbacks:
            try:
                callback()
            except Exception:
                logger.exception("Interrupt cancellation callback failed")

    def register_cancel_callback(self, callback: Callable[[], None]) -> str:
        """Register a wake-up callback for the active async operation.

        If interruption won the race before registration, invoke the callback
        immediately.  The returned token must be passed to
        :meth:`unregister_cancel_callback` when the operation finishes.
        """
        token = uuid.uuid4().hex
        with self._callback_lock:
            self._cancel_callbacks[token] = callback
            interrupted = self._interrupted.is_set()

        if interrupted:
            try:
                callback()
            except Exception:
                logger.exception("Late interrupt cancellation callback failed")
        return token

    def unregister_cancel_callback(self, token: str) -> None:
        """Remove a previously registered cancellation callback."""
        with self._callback_lock:
            self._cancel_callbacks.pop(token, None)

    @property
    def is_interrupted(self) -> bool:
        """Check if interrupt has been signaled."""
        return self._interrupted.is_set()

    def check(self):
        """Raise ExecutionInterrupted if interrupted."""
        if self._interrupted.is_set():
            raise ExecutionInterrupted("Execution interrupted by user")

    def reset(self):
        """Clear the interrupt signal for a new execution cycle."""
        with self._callback_lock:
            self._interrupted.clear()


class PendingInputQueue:
    """Thread-safe FIFO of free-text user messages staged during an agent run.

    Producer side (TUI Enter handler, API ``/insert`` route) calls
    :meth:`push`. Consumer side (``call_model_input_filter`` closure,
    chat-layer auto-continuation) calls :meth:`drain`, which empties the
    queue in one shot — every staged message is delivered to the next
    LLM turn. A hard ceiling of :attr:`MAX_PENDING_ITEMS` protects
    against runaway producers.
    """

    MAX_PENDING_ITEMS = 200

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: "deque[str]" = deque(maxlen=self.MAX_PENDING_ITEMS)

    def push(self, text: str) -> None:
        with self._lock:
            if len(self._items) == self.MAX_PENDING_ITEMS:
                logger.warning("PendingInputQueue overflow; dropping oldest staged input.")
            self._items.append(text)

    def drain(self) -> List[str]:
        """Pop every queued item in FIFO order."""
        with self._lock:
            result = list(self._items)
            self._items.clear()
        return result

    def snapshot(self) -> List[str]:
        """Return a read-only copy of the current queue without consuming."""
        with self._lock:
            return list(self._items)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


@dataclass
class PendingInteraction:
    """Pending interaction waiting for user response"""

    action_id: str
    future: asyncio.Future
    choices: List[Dict[str, str]]
    allow_free_text: bool = False
    action_type: str = "request_choice"
    input_data: Optional[dict] = None
    created_at: datetime = field(default_factory=datetime.now)
    expiry: Optional[Future[None]] = None


class InteractionCancelled(Exception):
    """Raised when interaction is cancelled."""


class InteractionBroker:
    """Per-node broker for async user interactions.

    All answers use a unified ``List[List[str]]`` format:

    - Single question, single-select:  ``[["y"]]``
    - Single question, multi-select:   ``[["1", "3"]]``
    - Multiple questions:              ``[["ans1"], ["ans2"]]``
    - ESC / cancel:                    ``[[""]]``

    Single question::

        answers = await broker.request([
            InteractionEvent(title="Permission", content="Allow?",
                             choices={"y": "Yes", "n": "No"}, default_choice="n"),
        ])
        # answers == [["y"]]

    Batch questions::

        answers = await broker.request([
            InteractionEvent(title="DB", content="Which DB?",
                             choices={"1": "MySQL", "2": "PG"}),
            InteractionEvent(title="Desc", content="Description?",
                             allow_free_text=True),
        ])
        # answers == [["1"], ["some text"]]
    """

    _STOP_SENTINEL = object()

    def __init__(self):
        self._pending: Dict[str, PendingInteraction] = {}
        self._output_queue: asyncio.Queue[ActionHistory] = asyncio.Queue()
        self._lock: threading.Lock = threading.Lock()
        self._closed: bool = False

    def reset_queue(self) -> None:
        """Recreate the asyncio.Queue bound to the current event loop."""
        self._output_queue = asyncio.Queue()
        self._closed = False

    def close(self) -> None:
        """Place a sentinel so ``fetch()`` terminates naturally.

        Also cancels any pending interactions so callers blocked in
        ``request()`` are released with ``InteractionCancelled``.
        """
        if self._closed:
            return
        self._closed = True
        with self._lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for interaction in pending:
            if not interaction.future.done():
                try:
                    loop = interaction.future.get_loop()
                    loop.call_soon_threadsafe(
                        interaction.future.set_exception,
                        InteractionCancelled("Broker closed"),
                    )
                except RuntimeError:
                    pass
        self._output_queue.put_nowait(self._STOP_SENTINEL)

    def emit_user_insert(self, text: str) -> None:
        """Push a USER ``ActionHistory`` representing a mid-run insertion.

        Called from the model layer's ``call_model_input_filter`` the moment
        a queued mid-run message is actually being flushed into the next
        LLM turn. Surfacing the action through the broker's output queue
        makes it visible both to the TUI (which renders the merged action
        stream) and to the API SSE stream (which serialises the same
        merged stream via :func:`action_to_sse_event`). The action is
        synchronous because the producer side is the SDK's asyncio loop —
        we only need to enqueue, not await a response.
        """
        if self._closed:
            logger.debug("InteractionBroker.emit_user_insert called after close(); ignored")
            return
        input_data = {"user_message": text, "source": "mid_run_insert"}
        content_id = getattr(text, "content_id", None)
        if content_id is not None:
            input_data["message_content_id"] = content_id
        action = ActionHistory(
            action_id=str(uuid.uuid4()),
            role=ActionRole.USER,
            status=ActionStatus.SUCCESS,
            action_type="user_insert",
            messages=text,
            input=input_data,
            output={"user_message": text},
        )
        self._output_queue.put_nowait(action)

    async def send(
        self,
        content: str,
        content_type: str = "markdown",
        role: ActionRole = ActionRole.ASSISTANT,
        action_type: str = "plan_preview",
    ) -> None:
        """Push a one-way SUCCESS action to the output queue.

        Unlike :meth:`request`, this does NOT register a pending future and
        does NOT wait for any user response. It is the right hook for
        showing the user a piece of content (e.g. a generated plan file)
        without an input prompt.
        """
        if self._closed:
            logger.warning("InteractionBroker.send() called after close()")
            return
        action = ActionHistory(
            action_id=str(uuid.uuid4()),
            role=role,
            status=ActionStatus.SUCCESS,
            action_type=action_type,
            messages=content,
            input={"content": content, "content_type": content_type},
            output={"content": content, "content_type": content_type},
        )
        self._output_queue.put_nowait(action)
        logger.debug(f"InteractionBroker: send queued action_type={action_type}")

    async def request(
        self, events: List["InteractionEvent"], *, timeout_seconds: float | None = None
    ) -> List[List[str]]:
        """Request user input. Blocks until user responds.

        Args:
            events: One or more InteractionEvent objects.
            timeout_seconds: Optional time allowed to answer after the prompt is queued.

        Returns:
            ``List[List[str]]`` — one inner list per event.
            Single-select answers have one element; multi-select may have more.

        Raises:
            InteractionCancelled: The question itself was cancelled — the broker
                was closed, or the user dismissed it (ESC submits ``[[""]]``).
                Callers turn this into a tool-level "cancelled" result.
            TimeoutError: The answer deadline passed before an answer was accepted.
            asyncio.CancelledError: The whole run is being cancelled. Propagates
                untouched so the task actually dies; see the handler below.
        """
        if self._closed:
            raise InteractionCancelled("Broker is already closed")
        if not events:
            raise InteractionCancelled("No questions to ask (empty events)")

        action_id = str(uuid.uuid4())
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        action_type = "request_batch" if len(events) > 1 else "request_choice"
        input_data = {"events": [ev.model_dump() for ev in events]}

        pending = PendingInteraction(
            action_id=action_id,
            future=future,
            choices=[ev.choices for ev in events],
            allow_free_text=any(ev.allow_free_text for ev in events),
            action_type=action_type,
            input_data=input_data,
        )

        with self._lock:
            self._pending[action_id] = pending

        if len(events) == 1:
            display_content = events[0].content
        else:
            lines = []
            for i, ev in enumerate(events, 1):
                lines.append(f"**{i}. {ev.content}**")
                if ev.choices:
                    opts = " / ".join(ev.choices.values())
                    lines.append(f"   Options: {opts}")
                else:
                    lines.append("   _(free text)_")
                lines.append("")
            display_content = "\n".join(lines)

        action = ActionHistory(
            action_id=action_id,
            role=ActionRole.INTERACTION,
            status=ActionStatus.PROCESSING,
            action_type=action_type,
            messages=display_content,
            input=input_data,
            output=None,
        )

        if not self._closed:
            self._output_queue.put_nowait(action)
        logger.debug(f"InteractionBroker: request queued with action_id={action_id}")

        deadline = loop.call_later(timeout_seconds, self._expire, action_id) if timeout_seconds is not None else None
        try:
            result = await future
            logger.debug(f"InteractionBroker: received response for action_id={action_id}: {result}")
            return result
        except asyncio.CancelledError as exc:
            with self._lock:
                self._pending.pop(action_id, None)
                expiry = pending.expiry
            if expiry is not None and not expiry.done():
                expiry.set_result(None)
            if exc.args == ("permission_mode_changed",) and not self._closed:
                self._output_queue.put_nowait(
                    ActionHistory(
                        action_id=action_id,
                        role=ActionRole.INTERACTION,
                        status=ActionStatus.SUCCESS,
                        action_type=action_type,
                        input=input_data,
                        output={"resolution": "permission_mode_changed"},
                    )
                )
            # Re-raise, never downgrade to InteractionCancelled. Cancellation
            # here means the *run* is being torn down (``/chat/stop`` cancels the
            # task; a dropped SSE client cancels the generator), and swallowing
            # CancelledError leaves that task alive: ``ask_user`` would catch the
            # downgraded error, hand the model "User cancelled the question" as
            # an ordinary tool result, and the LLM would carry on to its next
            # action — after the caller was told the run had stopped.
            raise
        finally:
            if deadline is not None:
                deadline.cancel()

    def watch_expiry(self, action_id: str) -> Future[None]:
        """Signal a local collector when its prompt expires or is already gone.

        The collector can block consumption of the action stream, so notify it
        on the same deadline that enqueues the timeout notice.
        """
        with self._lock:
            pending = self._pending.get(action_id)
            if pending is not None:
                if pending.expiry is None:
                    pending.expiry = Future()
                return pending.expiry
        expired: Future[None] = Future()
        expired.set_result(None)
        return expired

    def _expire(self, action_id: str) -> None:
        with self._lock:
            pending = self._pending.pop(action_id, None)
        if pending is None or pending.future.done():
            return
        pending.future.set_exception(TimeoutError("No response to the permission prompt"))
        if pending.expiry is not None:
            pending.expiry.set_result(None)
        if not self._closed:
            self._output_queue.put_nowait(
                ActionHistory(
                    action_id=str(uuid.uuid4()),
                    role=ActionRole.INTERACTION,
                    status=ActionStatus.SUCCESS,
                    action_type=pending.action_type,
                    output={
                        "content": "The permission request expired before it was answered.",
                        "timed_out_interaction_id": action_id,
                    },
                )
            )

    async def fetch(self) -> AsyncGenerator[ActionHistory, None]:
        """Async generator that yields ActionHistory objects for interactions."""
        while True:
            try:
                item = await self._output_queue.get()
                if item is self._STOP_SENTINEL:
                    return
                yield item
            except asyncio.CancelledError:
                break

    async def submit(self, action_id: str, answers: List[List[str]]) -> bool:
        """Submit user response for a pending interaction.

        After resolving the pending future, a SUCCESS ``ActionHistory`` is
        automatically enqueued.

        Args:
            action_id: The action_id from the INTERACTION ActionHistory.
            answers: ``List[List[str]]`` — one inner list per question.
                Single-select: ``[["y"]]``.  Multi-select: ``[["1","3"]]``.
                Batch: ``[["a"], ["b"]]``.

        Returns:
            True if submission was successful, False otherwise.
        """
        if not isinstance(answers, list) or not all(
            isinstance(inner, list) and all(isinstance(v, str) for v in inner) for inner in answers
        ):
            logger.warning(
                f"InteractionBroker: submit requires List[List[str]], got {type(answers).__name__}={answers!r}"
            )
            return False

        with self._lock:
            if action_id not in self._pending:
                logger.warning(f"InteractionBroker: submit called with unknown action_id={action_id}")
                return False

            pending = self._pending.get(action_id)

            # Validate: for each question with concrete choices (non free-text),
            # every answer value must be a valid choice key.
            for i, answer_list in enumerate(answers):
                if i >= len(pending.choices):
                    break
                ch = pending.choices[i]
                if not ch or pending.allow_free_text:
                    continue
                for val in answer_list:
                    if val and val not in ch:
                        logger.warning(
                            f"InteractionBroker: invalid choice '{val}' for question {i}, not in {list(ch.keys())}"
                        )
                        return False

            self._pending.pop(action_id, None)

        future = pending.future
        if future.done():
            return False
        if not self._closed:
            success_action = ActionHistory(
                action_id=action_id,
                role=ActionRole.INTERACTION,
                status=ActionStatus.SUCCESS,
                action_type=pending.action_type,
                messages="",
                input=pending.input_data,
                output={"user_choice": answers},
            )
            self._output_queue.put_nowait(success_action)

        loop = future.get_loop()
        if loop is asyncio.get_running_loop():
            future.set_result(answers)
        else:

            def deliver() -> None:
                if not future.done():
                    future.set_result(answers)

            loop.call_soon_threadsafe(deliver)
        logger.debug(f"InteractionBroker: submitted response for action_id={action_id}")

        return True

    @property
    def has_pending(self) -> bool:
        """Check if there are pending interactions waiting for response."""
        return len(self._pending) > 0

    def is_pending(self, action_id: str) -> bool:
        """Check whether ``action_id`` is still waiting for a response."""
        with self._lock:
            return action_id in self._pending

    def is_queue_empty(self) -> bool:
        """Check if the output queue is empty."""
        return self._output_queue.empty()


async def auto_submit_interaction(broker: InteractionBroker, action: ActionHistory) -> None:
    """Auto-submit default choice for a PROCESSING interaction action.

    Used by non-interactive CLI mode and Web executor to automatically
    resolve pending interactions without user input.
    """
    from datus.schemas.interaction_event import InteractionEvent

    events = InteractionEvent.from_broker_input(action.input or {})
    if not events:
        await broker.submit(action.action_id, [[""]])
        logger.warning("Auto-submit: empty events list, submitted empty string")
        return

    answers: List[List[str]] = []
    for ev in events:
        if ev.choices and ev.default_choice:
            answers.append([ev.default_choice])
        elif ev.choices:
            answers.append([next(iter(ev.choices.keys()))])
        else:
            answers.append([""])
    await broker.submit(action.action_id, answers)
    logger.info(f"Auto-submitted {len(answers)} answer(s)")


async def merge_interaction_stream(
    execute_stream: AsyncGenerator[ActionHistory, None],
    broker: InteractionBroker,
) -> AsyncGenerator[ActionHistory, None]:
    """Merge execute_stream output with interaction broker output."""
    from datus.schemas.action_bus import ActionBus

    bus = ActionBus()
    async for action in bus.merge(execute_stream, broker.fetch(), on_primary_done=broker.close):
        yield action
