"""Request-local timing for synchronous session reads dispatched to a worker."""

import asyncio
from contextvars import ContextVar
from time import perf_counter
from typing import Callable, TypeVar

from datus.utils.loggings import get_logger

logger = get_logger(__name__)
_T = TypeVar("_T")


class _ReadTiming:
    def __init__(self) -> None:
        self.start = self.since = perf_counter()
        self.stage = "queue"
        self.elapsed: dict[str, float] = {}

    def advance(self, stage: str) -> None:
        now = perf_counter()
        self.elapsed[self.stage] = self.elapsed.get(self.stage, 0.0) + (now - self.since) * 1000
        self.stage, self.since = stage, now


_current: ContextVar[_ReadTiming | None] = ContextVar("session_read_timing", default=None)


def read_stage(stage: str) -> None:
    """Record a boundary, accumulating repeated stages across a page of sessions."""
    timing = _current.get()
    if timing is not None:
        timing.advance(stage)


async def run_session_read(operation: str, read: Callable[[], _T], timeout: float) -> _T:
    timing = _ReadTiming()

    def worker() -> _T:
        token = _current.set(timing)
        try:
            timing.advance("setup")
            return read()
        finally:
            _current.reset(token)
            timing.advance("done")
            # Keep numeric details in the event text: hosts filter custom log fields.
            stages = " ".join(f"{key}_ms={value:.2f}" for key, value in timing.elapsed.items())
            logger.info(
                f"chat.read_finished operation={operation} {stages}", duration_ms=round(sum(timing.elapsed.values()), 2)
            )

    try:
        return await asyncio.wait_for(asyncio.to_thread(worker), timeout=timeout)
    except TimeoutError:
        # The worker can outlive wait_for. Only inspect its current stage here.
        logger.warning(
            f"chat.read_timeout operation={operation} stage={timing.stage}",
            duration_ms=round((perf_counter() - timing.start) * 1000, 2),
        )
        raise
