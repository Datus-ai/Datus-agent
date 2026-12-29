"""Session timing must survive an HTTP timeout without logging user data."""

import asyncio
import threading
from unittest.mock import patch

import pytest

from datus.utils.session_read_timing import read_stage, run_session_read


@pytest.mark.asyncio
async def test_read_reports_active_stage_and_late_completion():
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    timeouts = []

    def blocked_read():
        read_stage("sqlite_open")
        entered.set()
        release.wait(5)
        return "private response"

    async def expire_after_start(awaitable, timeout):
        timeouts.append(timeout)
        task = asyncio.create_task(awaitable)
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        raise TimeoutError

    with patch("datus.utils.session_read_timing.logger") as log:
        log.info.side_effect = lambda *args, **kwargs: finished.set()
        with patch("asyncio.wait_for", side_effect=expire_after_start):
            try:
                with pytest.raises(TimeoutError):
                    await run_session_read("sessions", blocked_read, timeout=2.5)
                assert timeouts == [2.5]
                assert "stage=sqlite_open" in log.warning.call_args.args[0]
            finally:
                release.set()

        assert await asyncio.to_thread(finished.wait, 3)
        report = log.info.call_args.args[0]
        assert "queue_ms=" in report and "sqlite_open_ms=" in report
        assert "private response" not in report
        assert log.info.call_args.kwargs["duration_ms"] >= 0
