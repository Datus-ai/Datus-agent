"""A permission profile scoped to one running chat and its interactive descendants."""

import asyncio
import threading
import weakref
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from typing import Any

from datus.tools.permission.profiles import build_user_overrides, get_profile

_UNSET = object()
_gate: ContextVar[tuple["LivePermissionProfile", int] | None] = ContextVar("permission_gate", default=None)


def _resolve_waiter(fut: asyncio.Future[None]) -> None:
    if not fut.done():
        fut.set_result(None)


@contextmanager
def guard_approval(live: "LivePermissionProfile | None") -> Iterator[bool]:
    """Guard a grant from the current gate, with the live lock before any manager lock."""
    gate = _gate.get()
    if live is None or gate is None or gate[0] is not live:
        yield True
        return
    with live._lock:
        yield live._generation == gate[1]


class LivePermissionProfile:
    def __init__(self, agent_config: Any, profile: str):
        self.agent_config = agent_config
        self.profile = profile
        self._lock = threading.Lock()
        self._generation: int = 0
        self._waiters: set[asyncio.Future[None]] = set()
        self._user_overrides: Any = _UNSET
        self._managers: weakref.WeakSet = weakref.WeakSet()

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @contextmanager
    def bind_gate(self, generation: int) -> Iterator[None]:
        token = _gate.set((self, generation))
        try:
            yield
        finally:
            _gate.reset(token)

    def watch(self) -> tuple[int, asyncio.Future[None]]:
        fut = asyncio.get_running_loop().create_future()
        with self._lock:
            self._waiters.add(fut)
            return self._generation, fut

    def unwatch(self, fut: asyncio.Future[None]) -> None:
        with self._lock:
            self._waiters.discard(fut)
        if not fut.done():
            fut.cancel()

    def _build_overrides(self, profile: str) -> Any:
        raw = getattr(self.agent_config, "_raw_permissions", {}) or {}
        return build_user_overrides(profile, {k: v for k, v in raw.items() if k != "profile"})

    def register(self, manager: Any) -> None:
        if manager is None:
            return
        with self._lock:
            # Construction can overlap a commit, including a same-profile rebuild.
            overrides = self._user_overrides
            if manager.active_profile != self.profile or (overrides is not _UNSET and manager not in self._managers):
                if overrides is _UNSET:
                    overrides = self._build_overrides(self.profile)
                manager.switch_profile(self.profile, user_overrides=overrides)
            manager.live_profile = self
            self._managers.add(manager)

    def switch(self, profile: str, *, user_overrides: Any = _UNSET, force: bool = False) -> None:
        get_profile(profile)  # Validate even when there are no managers yet.
        with self._lock:
            if profile == self.profile and not force:
                return
            overrides = self._build_overrides(profile) if user_overrides is _UNSET else user_overrides
            managers = list(self._managers)
            # Restore the exact configs and grants, including a manager that raised mid-rebuild.
            with ExitStack() as locks:
                for manager in managers:
                    locks.enter_context(manager._state_lock)
                snapshots = [(m, m.global_config, m.active_profile, dict(m._session_approvals)) for m in managers]
                try:
                    for manager in managers:
                        manager.switch_profile(profile, user_overrides=overrides)
                except Exception:
                    for manager, config, active, approvals in snapshots:
                        manager.global_config = config
                        manager.active_profile = active
                        manager._session_approvals.clear()
                        manager._session_approvals.update(approvals)
                    raise
                self.profile = profile
                self._user_overrides = overrides
                self._generation += 1
                waiters, self._waiters = self._waiters, set()

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        for fut in waiters:
            loop = fut.get_loop()
            if loop is running_loop:
                _resolve_waiter(fut)
            elif not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(_resolve_waiter, fut)
                except RuntimeError:
                    # The loop closed after is_closed(). The switch already committed.
                    continue
