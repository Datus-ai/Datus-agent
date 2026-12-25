"""Collect product function entries during Nightly test calls, including xdist workers."""

import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from types import CodeType

import pytest


class NightlyCalls:
    def __init__(self, directory: Path, root: Path) -> None:
        self.directory = directory
        self.prefix = str(root / "datus") + os.sep
        self.calls: dict[str, list[str]] = {}
        self.active: set[str] | None = None
        self.tool: int | None = None

    def _start(self, code: CodeType, offset: int) -> object:
        path = code.co_filename
        if not path.startswith(self.prefix) or not path.endswith(".py") or not code.co_flags & 1:
            return sys.monitoring.DISABLE
        if self.active is not None:
            symbol = code.co_qualname.partition(".<locals>.")[0]
            if "<" not in symbol:
                self.active.add(f"datus/{path[len(self.prefix) :]}::{symbol}")
        return None

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item: pytest.Item) -> Iterator[None]:
        if not item.nodeid.startswith(("tests/integration/", "tests/regression/", "tests/integration_tests/")):
            return (yield)
        if self.tool is None:
            # Leave coverage, profiling and debugger tools untouched.
            for tool in (3, 4):
                if sys.monitoring.get_tool(tool) is None:
                    sys.monitoring.use_tool_id(tool, "nightly-functions")
                    self.tool = tool
                    sys.monitoring.register_callback(tool, sys.monitoring.events.PY_START, self._start)
                    sys.monitoring.set_events(tool, sys.monitoring.events.PY_START)
                    break
            else:
                return (yield)
        calls: set[str] = set()
        self.active = calls
        try:
            result = yield
        finally:
            self.active = None
        if calls:
            self.calls[item.nodeid] = sorted(calls)
        return result

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error) -> None:
        if not error:
            self.calls.update(node.workeroutput.get("nightly_calls", {}))

    def finish(self, config: pytest.Config, passed: set[str]) -> None:
        if self.tool is not None:
            sys.monitoring.set_events(self.tool, 0)
            sys.monitoring.register_callback(self.tool, sys.monitoring.events.PY_START, None)
            sys.monitoring.free_tool_id(self.tool)
        if hasattr(config, "workeroutput"):
            config.workeroutput["nightly_calls"] = self.calls
            return
        confirmed = {case: calls for case, calls in self.calls.items() if case in passed}
        if confirmed:
            self.directory.mkdir(parents=True, exist_ok=True)
            name = Path(config.getoption("--gate-report")).name
            (self.directory / name).write_text(json.dumps(confirmed))
