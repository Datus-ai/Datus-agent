# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
"""Host-private, revision-bound recovery for built-in semantic modeling."""

from __future__ import annotations

import hashlib
import json
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from datus.storage.semantic_model.artifact_file import atomic_write_bytes, semantic_artifact_lock
from datus.tools.func_tool.fs_path_policy import PathZone
from datus.tools.semantic_tools.public_paths import SemanticPaths
from datus.utils.loggings import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from datus.agent.semantic_authoring_session import SemanticAuthoringSession


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class _Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal[1]
    identity: dict[str, str]
    semantic_model_file: str
    semantic_model_name: str
    target_mode: Literal["bound", "planned"]
    existed: bool
    baseline_sha256: str
    draft_sha256: str
    draft_content: str
    touched_metric_names: list[str]
    touched_dataset_names: list[str]
    planned_dataset_names: list[str]


class SemanticCheckpoints:
    """Keep independent pending files when a session switches targets."""

    def __init__(self, session: SemanticAuthoringSession, session_id: str, scope: str | None, parent: str | None):
        self.session = session
        config = session.agent_config
        self.root = Path(config.project_root).resolve()
        self.paths = SemanticPaths(self.root)
        self.identity = {
            "session_id": session_id or "",
            "parent": parent or "",
            "user_scope": scope or "",
            "session_directory": _digest(str(getattr(config, "session_dir", "")).encode()),
            "project": _digest(str(self.root).encode()),
            "datasource": config.current_datasource or "default",
            "authoring_scope": session.authoring_scope,
        }
        key = _digest(json.dumps(self.identity, sort_keys=True).encode())
        self.directory = self.root / ".datus" / "semantic_checkpoints" / key

    def _file(self, name: str) -> Path:
        return self.directory / (_digest(name.encode()) + ".json")

    def _private(self) -> bool:
        workspace = self.session.semantic_model_workspace
        return bool(
            workspace
            and self.directory.resolve() == self.directory
            and workspace.resolve_path(str(self.directory)).zone == PathZone.HIDDEN
        )

    def _read(self, path: Path) -> _Checkpoint:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Invalid checkpoint")
        record = _Checkpoint.model_validate_json(path.read_bytes())
        if (
            record.identity != self.identity
            or self._file(record.semantic_model_file) != path
            or not record.draft_content
            or Path(record.semantic_model_file).is_absolute()
            or _digest(record.draft_content.encode()) != record.draft_sha256
        ):
            raise ValueError("Invalid checkpoint")
        return record

    def _pending(self) -> list[_Checkpoint]:
        if not self.directory.is_dir() or not self._private():
            return []
        pending = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                record = self._read(path)
                target = self.session.osi_target_tools.canonical_path(record.semantic_model_file)
                if self.paths.public_path(target) == record.semantic_model_file:
                    pending.append(record)
            except (ValueError, OSError):
                continue
        return pending

    def notice(self) -> str:
        names = [record.semantic_model_file for record in self._pending()]
        if not names:
            return ""
        return (
            "Unpublished drafts are available after the previous turn limit: "
            + json.dumps(names)
            + ". Only when resuming authoring, bind, edit or validate the exact file to restore it. "
            "Revalidate and verify before delivery. Read-only questions do not require restoration."
        )

    def _save(self, target: Path, content: bytes) -> None:
        state = self.session.osi_target_state
        name = self.paths.public_path(target)
        if (
            not self.identity["session_id"]
            or not self._private()
            or self.session.osi_target_tools.canonical_path(name) != target
        ):
            raise ValueError("Checkpoint storage or target is unavailable")
        record = _Checkpoint(
            version=1,
            identity=self.identity,
            semantic_model_file=name,
            semantic_model_name=state.selected["semantic_model_name"],
            target_mode=state.mode,
            existed=state.artifact_snapshot_existed,
            baseline_sha256=_digest(state.artifact_snapshot_content),
            draft_sha256=_digest(content),
            draft_content=content.decode(),
            touched_metric_names=state.touched_metric_names,
            touched_dataset_names=state.touched_dataset_names,
            planned_dataset_names=state.planned_dataset_names,
        )
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        atomic_write_bytes(self._file(name), record.model_dump_json().encode(), mode=0o600)

    def interrupt(self) -> tuple[str, bool]:
        """Drain admitted work before locking. A deletion is only ever rolled back."""
        session = self.session
        session.exhausted = True
        session.close_turn_for_rollback()
        state = session.osi_target_state
        reason = "Semantic modeling reached the maximum number of turns."
        if session._reconciled_sha256 or not state.selected_path:
            return reason, False
        target = Path(state.selected_path)
        saved = False
        try:
            if not state.artifact_deleted:
                with semantic_artifact_lock(target, load_before_lock=False):
                    if session._reconciled_sha256 or not state.artifact_snapshot_path:
                        return reason, False
                    if session.semantic_plan_file_tool.turn_cancelled or not session.has_net_changes():
                        return reason, False
                    session._enforce_authoring_scope()
                    content = target.read_bytes()
                    if target.resolve() != target or _digest(content) != state.artifact_sha256:
                        raise ValueError("Authored revision changed")
                    self._save(target, content)
                    saved = True
        except Exception:
            # Never expose physical paths or the draft in provider-visible diagnostics.
            reason += " The current draft could not be saved."
        try:
            if state.artifact_snapshot_path:
                baseline, existed = state.artifact_snapshot_content, state.artifact_snapshot_existed
                if not session.rollback() or (target.read_bytes() != baseline if existed else target.exists()):
                    raise RuntimeError("Unconfirmed rollback")
        except Exception:
            reason += " Rollback could not be verified. Check the live model before continuing."
        if saved:
            reason += f" Unpublished draft saved for {self.paths.public_path(target)}. Resume with the same session_id and target."
        return reason, saved

    def restore(self, selector: str, model_name: str = "") -> bool:
        session = self.session
        tools = session.osi_target_tools
        state = session.osi_target_state
        if state.restored_from_checkpoint or state.artifact_deleted or not self.directory.is_dir():
            return False
        if not selector and model_name:
            matches = [r.semantic_model_file for r in self._pending() if r.semantic_model_name == model_name]
            if not matches:
                return False
            if len(matches) != 1:
                raise ValueError("Multiple drafts match this name. Supply the exact semantic_model_file.")
            selector = matches[0]
        target = tools.canonical_path(selector)
        name = self.paths.public_path(target)
        path = self._file(name)
        if not self._private():
            raise ValueError("Draft recovery storage is unavailable.")
        if not path.exists() and not path.is_symlink():
            return False
        with session.restore_admission():
            workspace = session.semantic_model_workspace
            resolved = workspace.resolve_path(str(target))
            if (
                resolved.zone != PathZone.INTERNAL
                or resolved.resolved != target
                or (workspace.path_allowed is not None and not workspace.path_allowed(target))
                or workspace.reject_write_policy(resolved, select_target=False)
            ):
                raise ValueError("Draft target is not writable.")
            if state.selected and state.selected_path != str(target):
                raise ValueError("Another semantic model is already selected.")
            try:
                # Deletion and editing recheck selection inside the artifact lock.
                # Do not hold the selection lock while waiting for either writer.
                with (
                    workspace.identity_mutation_lock(target),
                    semantic_artifact_lock(target, load_before_lock=False),
                    tools.selection_lock,
                ):
                    if state.restored_from_checkpoint:
                        return False
                    session.require_open_mutation()
                    if target.resolve() != target or tools.canonical_path(name) != target:
                        raise ValueError("Invalid draft target.")
                    record = self._read(path)
                    if record.semantic_model_file != name or (model_name and record.semantic_model_name != model_name):
                        raise ValueError("Draft model name mismatch.")
                    if tools._read_model_identity(record.draft_content.encode()) != (
                        record.semantic_model_name,
                        "model",
                    ):
                        raise ValueError("Invalid draft identity.")
                    baseline = target.read_bytes() if target.is_file() else b""
                    if record.existed != target.exists() or _digest(baseline) != record.baseline_sha256:
                        raise ValueError("Concurrent modification")
                    tools.resolve_target(name, model_name=record.semantic_model_name, allow_new=not record.existed)
                    if workspace.mutation_guard_error(target) is not None:
                        raise ValueError("Draft mutation is not permitted.")
                    state.mode = record.target_mode
                    state.record_artifact_snapshot(target, baseline, existed=record.existed)
                    try:
                        atomic_write_bytes(
                            target,
                            record.draft_content.encode(),
                            mode=state.artifact_snapshot_mode,
                            replace=record.existed,
                        )
                    except Exception:
                        state.clear_artifact_snapshot()
                        raise
                    state.artifact_sha256 = record.draft_sha256
                    state.target_mutated = True
                    state.touched_metric_names = record.touched_metric_names
                    state.touched_dataset_names = record.touched_dataset_names
                    state.planned_dataset_names = record.planned_dataset_names
                    state.restored_from_checkpoint = True
                    session.discard_cancelled_delivery()
                    session.generation_evidence.record_artifact_mutation(target)
                    session._invalidate_catalog()
                    return True
            except (ValueError, OSError) as exc:
                raise ValueError(
                    "Cannot restore draft: checkpoint is invalid or the live model changed. Check the target before retrying."
                ) from exc

    def clear(self, *, cancelled: bool = False) -> None:
        state = self.session.osi_target_state
        if not self.directory.is_dir() or not self._private():
            return
        try:
            if state.selected_path:
                self._file(self.paths.public_path(state.selected_path)).unlink(missing_ok=True)
            elif cancelled:
                for path in self.directory.glob("*.json"):
                    path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove a semantic modeling checkpoint.")
        for directory in (self.directory, self.directory.parent):
            with suppress(OSError):
                directory.rmdir()
