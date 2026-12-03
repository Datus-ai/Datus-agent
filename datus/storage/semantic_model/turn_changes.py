# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Capture the semantic YAML writes belonging to one web chat turn."""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from stat import S_ISREG
from threading import Lock
from typing import Iterator, Literal, TypedDict

from datus.utils.loggings import get_logger

logger = get_logger(__name__)


class SemanticModelChange(TypedDict):
    filePath: str
    changeType: Literal["added", "deleted", "modified"]
    oldText: str | None
    newText: str | None


class SemanticModelTurnChanges:
    """Keep immutable before/after contents from the turn's successful writes."""

    def __init__(self, project_root: str | Path):
        self._project = Path(project_root).resolve()
        self._root = self._project / "subject" / "semantic_models"
        self._writes: dict[str, tuple[str | None, str | None]] = {}
        self._lock = Lock()

    @contextmanager
    def activate(self) -> Iterator[None]:
        token = _active_changes.set(self)
        try:
            yield
        finally:
            _active_changes.reset(token)

    def relative_path(self, path: Path) -> str | None:
        if path.suffix.lower() not in {".yaml", ".yml"}:
            return None
        try:
            path = self._project / path
            resolved = path.resolve()
            if path.is_symlink() or not resolved.is_relative_to(self._root):
                return None
            return resolved.relative_to(self._project).as_posix()
        except (OSError, RuntimeError, ValueError):
            return None

    def record(self, path: str, before: str | None, after: str | None) -> None:
        if before == after:
            return
        with self._lock:
            previous = self._writes.get(path)
            # A different preimage means another writer intervened. Start at
            # this write rather than folding those unrelated bytes into our diff.
            baseline = previous[0] if previous is not None and previous[1] == before else before
            self._writes[path] = (baseline, after)

    def changes(self) -> list[SemanticModelChange]:
        with self._lock:
            return [
                {
                    "filePath": path,
                    "changeType": "added" if old is None else "deleted" if new is None else "modified",
                    "oldText": old,
                    "newText": new,
                }
                for path, (old, new) in sorted(self._writes.items())
                if old != new
            ]


_active_changes: ContextVar[SemanticModelTurnChanges | None] = ContextVar("semantic_model_turn_changes", default=None)


def _read_model(path: Path) -> str | None:
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        return None
    if not S_ISREG(mode):
        raise ValueError("Expected a regular semantic model file")
    return path.read_bytes().decode("utf-8")


@contextmanager
def track_semantic_model_write(path: Path) -> Iterator[None]:
    """Observe one committed write while the caller holds the file's mutation lock."""
    changes = _active_changes.get()
    relative = changes.relative_path(path) if changes is not None else None
    if relative is None:
        yield
        return

    try:
        before = _read_model(path)
    except (OSError, ValueError):
        logger.warning("Could not read semantic model before write: %s", relative, exc_info=True)
        yield
        return

    yield

    try:
        after = _read_model(path)
    except (OSError, ValueError):
        logger.warning("Could not read semantic model after write: %s", relative, exc_info=True)
    else:
        changes.record(relative, before, after)


def record_proxied_semantic_model_write(tool_name: str, args_str: str, receipt: dict) -> None:
    """Record an IDE write only for the file named by this successful tool call."""
    changes = _active_changes.get()
    if changes is None or tool_name not in {"write_file", "edit_file", "delete_file"}:
        return
    try:
        args = json.loads(args_str)
    except ValueError:
        return
    requested = args.get("path") if isinstance(args, dict) else None
    if not isinstance(requested, str):
        return
    try:
        before, after = receipt["oldText"], receipt["newText"]
    except KeyError:
        return
    if (after is None) != (tool_name == "delete_file"):
        return
    if (before is not None and not isinstance(before, str)) or (after is not None and not isinstance(after, str)):
        return
    relative = changes.relative_path(Path(requested))
    if relative is not None and relative == receipt.get("filePath"):
        changes.record(relative, before, after)
