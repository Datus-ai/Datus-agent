# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
"""Request-local state and protections shared by semantic authoring tools."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, Callable

import yaml

from datus.storage.semantic_model.artifact_file import (
    atomic_write_bytes,
    atomic_write_text,
    ontology_bundle_lock,
    ontology_dir_for_model,
    semantic_artifact_lock,
)
from datus.tools.func_tool.base import FuncToolResult
from datus.tools.func_tool.fs_path_policy import PathZone, ResolvedPath
from datus.tools.func_tool.generation_evidence import GenerationEvidence
from datus.tools.func_tool.osi_target_tools import OsiSemanticModelTargetState
from datus.tools.semantic_tools.metric_identity import metric_definitions, metric_uid, prepare_metric_uids
from datus.utils.loggings import get_logger
from datus.utils.ossie_format import load_osi_yaml, upgrade_document

logger = get_logger(__name__)


class SemanticModelWorkspace:
    """Share target revisions, validation and rollback across both editing surfaces.

    Access callbacks reuse the generic filesystem policy without depending on a
    semantic tool provider or maintaining another implementation of path rules.
    """

    def __init__(
        self,
        *,
        resolve_path: Callable[[str], ResolvedPath],
        reject_external_path: Callable[[ResolvedPath], FuncToolResult],
        strict: bool,
        mutation_guard: Callable[[Path], FuncToolResult | None],
        notify_mutation: Callable[[Path], None],
        set_tool_context: Callable[[Any], None],
        target_state: OsiSemanticModelTargetState | None = None,
        generation_evidence: GenerationEvidence | None = None,
    ) -> None:
        """Bind generic path access and request-local semantic authoring state."""
        self.resolve_path = resolve_path
        self._reject_external_path = reject_external_path
        self.strict = strict
        self.mutation_guard_error = mutation_guard
        self.notify_mutation = notify_mutation
        self.set_tool_context = set_tool_context
        self.target_state = target_state
        self.generation_evidence = generation_evidence
        self.agent_config: Any = None
        self.path_allowed: Callable[[Path], bool] | None = None
        self.delete_precondition: Callable[[], None] | None = None
        self.delete_admission: Callable[[], AbstractContextManager[None]] | None = None
        self.notify_deletion: Callable[[Path], None] | None = None
        self.write_precondition: Callable[[], None] | None = None
        self.resolve_target: Callable[[Path, str], None] | None = None

    def require_metric_revision(self, path: str | Path) -> None:
        """Require the current bytes of the selected existing or planned model."""
        error = self.mutation_guard_error(Path(path))
        if error is not None:
            raise ValueError(error.error or "Semantic-model mutation is not permitted")
        self.target_state.require_selected_revision(path)

    def check_write_target(self, path: Path, create_model_name: str = "") -> FuncToolResult | None:
        """Select or recheck the exact target under the caller's artifact lock."""
        if self.resolve_target is not None:
            try:
                self.resolve_target(path, create_model_name)
            except (ValueError, OSError) as exc:
                return FuncToolResult(success=0, error=str(exc))
        return self.mutation_guard_error(path)

    def reject_write_policy(
        self, resolved: ResolvedPath, create_model_name: str = "", *, select_target: bool = True
    ) -> FuncToolResult | None:
        """Reject hidden, strict external and read-only paths before any write."""
        if not resolved.raw.strip():
            return FuncToolResult(success=0, error="An explicit semantic model path is required.")
        if resolved.zone == PathZone.HIDDEN:
            return FuncToolResult(success=0, error=f"File not found: {resolved.display}")
        if self.strict and resolved.zone == PathZone.EXTERNAL:
            return self._reject_external_path(resolved)
        if resolved.read_only:
            return FuncToolResult(success=0, error=f"Read-only path: {resolved.display} cannot be modified.")
        if self.write_precondition is not None:
            try:
                self.write_precondition()
            except ValueError as exc:
                return FuncToolResult(success=0, error=str(exc))
        if select_target and self.resolve_target is not None:
            # Resolve before any lock can create sidecars. Editors check the revision
            # and creation conflicts again after acquiring their locks.
            return self.check_write_target(resolved.resolved, create_model_name)
        return None

    def rollback_failed_authoring(self) -> bool:
        """Restore the artifact revision captured before this request's first mutation."""
        state = self.target_state
        if state is None or state.artifact_snapshot_content is None or not state.artifact_snapshot_path:
            return False

        target_path = Path(state.artifact_snapshot_path)
        original_content = state.artifact_snapshot_content
        recreation_error = "The deleted semantic model was recreated concurrently. Its replacement was preserved."
        if state.artifact_deleted and (target_path.is_symlink() or target_path.resolve() != target_path):
            state.clear_artifact_snapshot()
            raise RuntimeError(recreation_error)
        with semantic_artifact_lock(target_path, load_before_lock=False):
            try:
                if state.artifact_deleted and (
                    target_path.is_symlink() or target_path.resolve() != target_path or target_path.exists()
                ):
                    state.clear_artifact_snapshot()
                    raise RuntimeError(recreation_error)
                current = target_path.read_bytes() if target_path.is_file() else None
                current_revision = hashlib.sha256(current).hexdigest() if current is not None else ""
                if state.artifact_sha256 and current_revision != state.artifact_sha256:
                    state.clear_artifact_snapshot()
                    raise RuntimeError("The semantic model changed concurrently. Its newer contents were preserved.")
                if state.artifact_snapshot_existed:
                    atomic_write_bytes(
                        target_path,
                        original_content,
                        mode=state.artifact_snapshot_mode,
                        replace=not state.artifact_deleted,
                    )
                    rollback_content: bytes | None = original_content
                else:
                    target_path.unlink(missing_ok=True)
                    rollback_content = None
            except FileExistsError as exc:
                if not state.artifact_deleted:
                    return False
                state.clear_artifact_snapshot()
                raise RuntimeError(recreation_error) from exc
            except OSError:
                return False
            if state.artifact_deleted:
                from datus.storage.semantic_model.sync_state import forget_digests
                from datus.tools.semantic_tools.dosi.engine import evict_shared_engine_handles

                # An external reconcile may have observed the temporary absence.
                if self.agent_config is not None:
                    try:
                        forget_digests(self.agent_config, self.agent_config.current_datasource, [str(target_path)])
                    except Exception:
                        logger.warning("Could not invalidate restored semantic model digest", exc_info=True)
                evict_shared_engine_handles(target_path)
            if self.generation_evidence is not None:
                self.generation_evidence.record_artifact_mutation(target_path)
            state.record_artifact_rollback(rollback_content)
        return True

    @contextmanager
    def identity_mutation_lock(self, target: Path) -> Iterator[Path | None]:
        """Serialize identity-changing writes with draft publication."""
        from datus.agent.node.semantic_authoring import osi_semantic_model_directory

        directory = osi_semantic_model_directory(self.agent_config)
        if directory is None or not target.resolve().is_relative_to(directory.resolve()):
            yield None
            return

        # Managed projects already have a cross-process bundle lock. For a
        # standalone datasource directory, use that same lock on its root.
        lock_scope = ontology_dir_for_model(directory) or directory / "ontology"
        with ontology_bundle_lock(lock_scope, create=True):
            yield directory

    @staticmethod
    def validate_identities(directory: Path | None, target: Path, document: dict[str, Any]) -> str | None:
        """Check the candidate against live sibling identities without disclosing them."""
        from datus.tools.semantic_tools.dosi.runtime import DosiRuntime

        if directory is None:
            return None
        issues = DosiRuntime.datasource_identity_issues(directory, target, candidate=document)
        return issues[0].message if issues else None

    def validate_document(self, document: dict[str, Any] | str) -> str | None:
        """Validate the complete OSI document before committing a mutation."""
        from datus.agent.node.semantic_authoring import (
            validate_osi_authoring_document,
        )

        return validate_osi_authoring_document(document)

    def ensure_metric_uids(self, path: str) -> dict[str, str]:
        """Host-only preparation before final validation; never an LLM tool."""
        target_path = self.resolve_path(path).resolved
        with semantic_artifact_lock(target_path, load_before_lock=False):
            self.require_metric_revision(target_path)
            original_content = target_path.read_bytes()
            document = load_osi_yaml(original_content)
            upgraded = upgrade_document(document)
            changed = prepare_metric_uids(document)
            if changed or upgraded:
                serialized = yaml.safe_dump(document, allow_unicode=True, sort_keys=False)
                self.target_state.record_artifact_snapshot(target_path, original_content)
                atomic_write_text(target_path, serialized)
                try:
                    self.notify_mutation(target_path)
                finally:
                    # The replacement already succeeded. Rollback must use the committed bytes
                    # even if notification fails or observes a newer revision.
                    self.target_state.record_metric_touch(target_path, serialized.encode("utf-8"), changed)
            return {name: metric_uid(metric) for name, metric in metric_definitions(document).items()}

    @staticmethod
    def query_source_extensions(value: Any) -> list[dict[str, Any]]:
        """Stamp query-backed datasets with the active Datus extension version."""
        from datus.tools.semantic_tools.dosi.engine import datus_extension_version

        version = datus_extension_version()
        extensions = list(value) if isinstance(value, list) else ([value] if isinstance(value, dict) else [])
        for extension in extensions:
            if not isinstance(extension, dict) or str(extension.get("vendor_name") or "").upper() != "DATUS":
                continue
            data = extension.get("data")
            if isinstance(data, str):
                # A payload written as JSON text, as the 0.2 format did.
                try:
                    data = json.loads(data)
                except json.JSONDecodeError:
                    data = {}
            parsed = dict(data) if isinstance(data, dict) else {}
            extension["data"] = {**parsed, "source_type": "query", "v": version}
            return extensions
        extensions.append({"vendor_name": "DATUS", "data": {"source_type": "query", "v": version}})
        return extensions
