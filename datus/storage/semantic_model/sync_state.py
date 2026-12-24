# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""The content digest each semantic YAML file had when it was last projected.

A file edited outside the validating save path — an agent's ``edit_file``, a
shell ``sed``, a ``git pull`` — is only noticed by comparing what is on disk
with what the Knowledge Base was built from. Only a full-file projection is
recorded, and any path that changes the KB otherwise forgets the entry, so a
stale entry can only cause one redundant re-sync, never a missed one.

With no entries at all (first run, or the state file lost) a reconcile trusts
only the files whose projection still matches what they declare — by metric
names and dataset presence — and re-projects the rest. An expression edited in
place while no state existed is the one change that goes unnoticed.
"""

from __future__ import annotations

import hashlib
import json
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional

from datus.utils.loggings import get_logger

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback for local development
    fcntl = None

if TYPE_CHECKING:
    from datus.configuration.agent_config import AgentConfig

logger = get_logger(__name__)

# Bump when unchanged YAML must be projected again after a KB schema change.
PROJECTION_VERSION = "v2"
_STATE_FILE = "semantic_sync_state.json"
_lock = threading.Lock()


def file_digest(path: Path) -> Optional[str]:
    try:
        return f"{PROJECTION_VERSION}:{hashlib.sha256(path.read_bytes()).hexdigest()}"
    except OSError:
        return None


def load_digests(agent_config: "AgentConfig", datasource: str) -> Optional[Dict[str, str]]:
    """``{yaml_path: digest}`` for ``datasource``, or ``None`` when never recorded."""
    state = _read(agent_config)
    if state is None or datasource not in state:
        return None
    return dict(state[datasource])


def record_digests(agent_config: "AgentConfig", datasource: str, digests: Dict[str, str]) -> None:
    normalized = {state_key(path): digest for path, digest in digests.items()}
    _update(agent_config, datasource, lambda entries: entries.update(normalized))


def forget_digests(agent_config: "AgentConfig", datasource: str, yaml_paths: Iterable[str]) -> None:
    paths = {state_key(path) for path in yaml_paths}
    if paths:
        _update(agent_config, datasource, lambda entries: [entries.pop(path, None) for path in paths])


def state_key(path) -> str:
    """Callers pass the same file resolved or not; key it one way."""
    return str(Path(str(path)).expanduser().resolve(strict=False))


def _state_path(agent_config: "AgentConfig", filename: str = _STATE_FILE) -> Optional[Path]:
    try:
        return Path(agent_config.path_manager.project_data_dir) / filename
    except Exception:  # noqa: BLE001 - no project dir means nothing to track
        return None


@contextmanager
def _exclusive(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.with_name(f"{path.name}.lock").open("a+", encoding="utf-8") as lock_file:
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _read(agent_config: "AgentConfig", filename: str = _STATE_FILE) -> Optional[Dict[str, Dict[str, Any]]]:
    path = _state_path(agent_config, filename)
    if path is None or not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning(f"Ignoring unreadable semantic sync state at {path}")
        return None
    return state if isinstance(state, dict) else None


def _update(agent_config: "AgentConfig", datasource: str, change, filename: str = _STATE_FILE) -> None:
    from datus.storage.semantic_model.artifact_file import atomic_write_text

    path = _state_path(agent_config, filename)
    if path is None:
        return
    # Across processes too: a writer holding an older snapshot would otherwise
    # restore a digest another one just forgot.
    with _exclusive(path):
        state = _read(agent_config, filename) or {}
        entries = dict(state.get(datasource) or {})
        change(entries)
        state[datasource] = entries
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(path, json.dumps(state, indent=2, sort_keys=True))
        except OSError:
            logger.warning(f"Failed to write semantic sync state at {path}", exc_info=True)


# Keep failed inputs separate from successful KB projections, including for
# older readers sharing a project during an upgrade.
_FAILURE_FILE = "semantic_compile_failures.json"


def load_compile_failures(agent_config: "AgentConfig", datasource: str) -> dict[str, dict[str, str]]:
    return (_read(agent_config, _FAILURE_FILE) or {}).get(datasource, {})


def update_compile_failures(agent_config: "AgentConfig", datasource: str, previous: dict, current: dict) -> None:
    if previous == current:
        return

    def apply(entries: dict) -> None:
        for path in previous.keys() - current.keys():
            if entries.get(path) == previous[path]:
                entries.pop(path, None)
        entries.update({path: info for path, info in current.items() if previous.get(path) != info})

    try:
        _update(agent_config, datasource, apply, _FAILURE_FILE)
    except OSError:
        # The failure cache is optional, even when its lock cannot be opened.
        logger.warning("Could not update semantic compile failures for %s", datasource, exc_info=True)
